"""
DermAI - Profesyonel Yapay Zeka ve Bilgisayarlı Görü Tabanlı Cilt Analiz Motoru
=============================================================================
Mimari Yenilikler ve Teşhis Doğruluğu:
1. YuNet DNN + Anatomik Çokgen (Polygonal) Yüz ve Bölge İzolasyonu:
  - Alın, Yanaklar (Malar Zone), Burun Sırtı ve Çene/Alt Yüz bölgeleri seçilir.
  - Saç telleri (kahkül/alın saçları), kulaklar, boyun, kıyafet yakası elenir.
  - Kaşlar, göz kapakları, kirpikler, burun delikleri, bıyık ve sakal kılları
     anatomik olarak dışlanır; kıl köklerinin leke sayılması engellenir.
- Çene bölgesi: sakal yoğunluğu referans ten parlaklığına göre ölçülür;
     seyrek sakal/kıl temizlenip çene analize katılır, çok sakallıysa dışlanır.
2. Klinik Seviye Görünür Medikal Yeşil Teşhis Katmanı.
3. Çift Eksenli Dermatolojik Lezyon Ayrımı (Kişiselleştirilmiş Bazal Normalizasyon).
4. Haralick GLCM (Gray-Level Co-occurrence Matrix) Doku & Kırışıklık Analizi.
5. CNN (Derin Öğrenme) Sınıflandırıcıları (ONNX): açık veri setleriyle eğitilmiş transfer-learning
   modelleri (cilt durumu, cilt tipi). Modeller ai_service/models/ klasöründe yoksa devre dışı kalır;
   klasik analiz (renk eşikleme + doku analizi) her durumda çalışır. Sonuçlar hibrit olarak birleştirilir.
"""

import json
import os
import sys
import cv2
import numpy as np
import base64

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "training")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from preprocess import square_crop, resize_square
    from cnn_model import CnnService
except ImportError:
    def square_crop(img, box):
        x, y, w, h = [int(v) for v in box]
        ih, iw = img.shape[:2]
        side = max(w, h)
        cx, cy = x + w // 2, y + h // 2
        x0 = max(0, cx - side // 2)
        y0 = max(0, cy - side // 2)
        x1 = min(iw, x0 + side)
        y1 = min(ih, y0 + side)
        return img[y0:y1, x0:x1]

    def resize_square(img, size=256):
        if img is None or img.size == 0:
            return np.zeros((size, size, 3), dtype=np.uint8)
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)

    class CnnService:
        """ai_service/models/ altındaki skin_cnn.onnx + skin_cnn_meta.json modelini yükleyen yerleşik ONNX servisi."""

        def __init__(self):
            self.available = False
            self.models = {}
            self.errors = []
            self._sessions = {}
            self._metas = {}

            models_dir = os.path.join(_HERE, "models")
            onnx_path = os.path.join(models_dir, "skin_cnn.onnx")
            meta_path = os.path.join(models_dir, "skin_cnn_meta.json")
            if not (os.path.exists(onnx_path) and os.path.exists(meta_path)):
                return

            try:
                import onnxruntime as ort
            except ImportError:
                self.errors.append("onnxruntime kurulu değil: .venv içinde 'pip install onnxruntime' çalıştırın.")
                return

            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
                self._sessions["condition"] = sess
                self._metas["condition"] = meta
                self.models["condition"] = onnx_path
                self.available = True
            except Exception as exc:
                self.errors.append(f"ONNX yükleme hatası: {exc}")

        def predict_all(self, img_bgr: np.ndarray) -> dict:
            out = {}
            for name, sess in self._sessions.items():
                meta = self._metas[name]
                size = int(meta.get("input_size", 224))
                mean = np.array(meta.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
                std = np.array(meta.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
                rgb = cv2.cvtColor(cv2.resize(img_bgr, (size, size)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                norm = (rgb - mean) / std
                inp = np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)

                input_name = sess.get_inputs()[0].name
                logits = sess.run(None, {input_name: inp})[0][0]
                exp = np.exp(logits - np.max(logits))
                probs = exp / (np.sum(exp) + 1e-8)
                idx = int(np.argmax(probs))

                class_names = meta.get("class_names", [])
                tr_labels = meta.get("turkish_labels", {})
                label = class_names[idx] if idx < len(class_names) else str(idx)
                out[name] = {
                    "label": label,
                    "label_display": tr_labels.get(label, label),
                    "confidence": round(float(probs[idx]), 4),
                    "probabilities": {
                        (class_names[i] if i < len(class_names) else str(i)): round(float(probs[i]), 4)
                        for i in range(len(probs))
                    },
                }
            return out


# CNN sonucunun genel sağlık puanına etkisi (eğitimden sonra kendi verinizle kalibre edin)
CNN_MAX_PENALTY = 15.0        # en fazla kaç puan düşürülebilir
CNN_MIN_CONFIDENCE = 0.60     # bundan düşük güvenli tahminler puanı etkilemez
CNN_HEALTHY_LABELS = {"normal", "saglikli", "sağlıklı", "healthy", "healthy_clear", "clear"}


def hysteresis(strong, weak):
    """Histerezis eşikleme: güçlü piksel içeren zayıf-eşikli bağlı bileşenleri tutar (gerçek leke boyutunu verir)."""
    weak_u8 = (weak | strong).astype(np.uint8)
    n, labels = cv2.connectedComponents(weak_u8, connectivity=8)
    keep = np.unique(labels[strong])
    keep = keep[keep > 0]
    return np.isin(labels, keep)


# Ten rengi aralığı (YCrCb): kırmızı lezyonlar ve koyu ten tonları dışarıda kalmasın diye geniş tutuldu
SKIN_LO = np.array([30, 130, 75], dtype=np.uint8)
SKIN_HI = np.array([255, 210, 135], dtype=np.uint8)

# Leke tespiti eşikleri (z-skoru: kişinin kendi cildindeki dağılıma göre; delta: a*/L birimi)
EDGE_MARGIN = 0.07                       # tespit için bölge kenarından içeri çekilme (ed oranı)
HYST_RATIO = 0.55                        # zayıf eşik = güçlü eşik x bu oran
MIN_SPOT_AREA = 2.5                      # piksel; düşük çözünürlükte küçük sivilceleri korur, gürültüyü eler
RED_Z, RED_MIN_DELTA = 3.0, 3.2          # küçük kızarıklık / akne benzeri odaklar
DARK_Z, DARK_MIN_DELTA = 3.6, 10.5       # koyu odak / ben ve sivilce izleri
DIFFUSE_MIN_AREA = 0.025                 # bölgesel egzama (kaş ortası/alın/dudak çevresi) en küçük alan oranı

# DERMAI_DEBUG=1 ortam değişkeni ile terminale ek bilgi yazdırılır ve debug_mask.png kaydedilir
BEARD_HEAVY_RATIO = 0.45   # bu orandan fazla koyu piksel -> yoğun sakal, çene dışlanır
BEARD_LIGHT_RATIO = 0.08   # bu orandan fazla -> seyrek sakal, kıl pikselleri temizlenir
DEBUG = os.environ.get("DERMAI_DEBUG", "0") == "1"

try:
    from skimage.feature import graycomatrix, graycoprops
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False


def _numpy_glcm_features(quantized, levels=16):
    """NumPy tabanlı hızlı Haralick Doku (GLCM) hesaplayıcı (skimage yedeği)."""
    pairs = [
        (quantized[:, :-1], quantized[:, 1:]),                # 0 derece (yatay)
        (quantized[:-1, :-1], quantized[1:, 1:]),            # 45 derece (çapraz)
        (quantized[:-1, :], quantized[1:, :]),                # 90 derece (dikey)
        (quantized[:-1, 1:], quantized[1:, :-1])             # 135 derece (ters çapraz)
    ]

    contrasts, homogeneities, energies, correlations, entropies = [], [], [], [], []

    for p1, p2 in pairs:
        f1 = p1.ravel()
        f2 = p2.ravel()
        mat = np.zeros((levels, levels), dtype=np.float64)
        np.add.at(mat, (f1, f2), 1)
        mat = mat + mat.T
        total = mat.sum()
        if total > 0:
            mat /= total

        i, j = np.indices((levels, levels))
        diff = i - j
        contrast = np.sum((diff ** 2) * mat)
        homogeneity = np.sum(mat / (1.0 + np.abs(diff)))
        energy = np.sum(mat ** 2)
        nz = mat[mat > 0]
        entropy = float(-np.sum(nz * np.log2(nz)))

        mi = np.sum(i * mat)
        mj = np.sum(j * mat)
        si = np.sqrt(np.sum(((i - mi) ** 2) * mat))
        sj = np.sqrt(np.sum(((j - mj) ** 2) * mat))
        correlation = np.sum((i - mi) * (j - mj) * mat) / (si * sj + 1e-8)

        contrasts.append(contrast)
        homogeneities.append(homogeneity)
        energies.append(energy)
        correlations.append(correlation)
        entropies.append(entropy)

    return {
        "contrast": float(np.mean(contrasts)),
        "homogeneity": float(np.mean(homogeneities)),
        "energy": float(np.mean(energies)),
        "correlation": float(np.mean(correlations)),
        "entropy": float(np.mean(entropies))
    }


class SkinAnalyzer:
    def __init__(self):
        # OpenCV YuNet Derin Öğrenme Yüz ve Landmark Tespit Modeli
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yunet.onnx")
        self.yunet_model_path = model_path
        self.has_yunet = os.path.exists(model_path) and hasattr(cv2, "FaceDetectorYN")
        print(f"[SkinAnalyzer] YuNet aktif mi: {self.has_yunet} (model: {model_path})")
        self.cnn = CnnService()
        if self.cnn.available:
            print(f"[SkinAnalyzer] CNN modelleri yüklendi: {list(self.cnn.models.keys())}")
        else:
            print("[SkinAnalyzer] CNN modeli yok (ai_service/models/): yalnızca klasik analiz çalışacak.",
                  self.cnn.errors if self.cnn.errors else "")
        if not self.has_yunet:
            print("[SkinAnalyzer] UYARI: yunet.onnx bulunamadı; yedek elips maskesi kullanılacak (çene analiz edilemez).")

    def decode_image(self, image_bytes: bytes) -> np.ndarray:
        """Bayt dizisinden OpenCV formatında (BGR) görsel okur ve normalize eder."""
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Görsel çözümlenemedi. Geçerli bir resim formatı yükleyiniz.")

        max_dim = 1200
        h, w = img.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        return img

    # ------------------------------------------------------------------ ortak yardımcılar
    @staticmethod
    def _odd(n, minimum=3):
        n = max(int(minimum), int(round(n)))
        return n if n % 2 == 1 else n + 1

    @staticmethod
    def _ellipse_kernel(k):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    def _finish_mask(self, roi, ed):
        """Morfolojik temizlik + çok küçük adacıkları ele (tümü yüz boyutuna göre ölçekli)."""
        roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN, self._ellipse_kernel(self._odd(0.03 * ed)))
        roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, self._ellipse_kernel(self._odd(0.05 * ed)))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(roi, connectivity=8)
        keep = np.zeros_like(roi)
        min_area = 0.02 * ed * ed
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                keep[labels == i] = 255
        return keep

    def _detect_face(self, img_bgr):
        """YuNet ile yüz ve 5 landmark bulur; yakın çekimlerde kenar boşluğu ekleyerek yeniden dener."""
        if not self.has_yunet:
            return None
        h, w = img_bgr.shape[:2]
        try:
            detector = cv2.FaceDetectorYN.create(self.yunet_model_path, "", (w, h), score_threshold=0.6)
            detector.setInputSize((w, h))
            _, faces = detector.detect(img_bgr)
            if faces is not None and len(faces) > 0:
                return sorted(faces, key=lambda f: f[14], reverse=True)[0]

            # Yakın çekim (alın/çene kırpılmış) fotoğraflar için padding ile yeniden dene
            pad_y, pad_x = int(0.25 * h), int(0.25 * w)
            padded = cv2.copyMakeBorder(img_bgr, pad_y, pad_y, pad_x, pad_x,
                                        cv2.BORDER_CONSTANT, value=(128, 128, 128))
            ph, pw = padded.shape[:2]
            for thr in (0.55, 0.40):
                det_p = cv2.FaceDetectorYN.create(self.yunet_model_path, "", (pw, ph), score_threshold=thr)
                det_p.setInputSize((pw, ph))
                _, faces_p = det_p.detect(padded)
                if faces_p is not None and len(faces_p) > 0:
                    f = sorted(faces_p, key=lambda x: x[14], reverse=True)[0].copy()
                    f[0] -= pad_x
                    f[1] -= pad_y
                    for idx in range(4, 14, 2):
                        f[idx] -= pad_x
                        f[idx + 1] -= pad_y
                    return f
        except Exception:
            return None
        return None

    def _fallback_skin(self, img_bgr, info):
        """YuNet yüzü bulamazsa: ten rengi bölgesine dayalı yedek elips maskesi (göz/dudak rengi elenir)."""
        h, w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        raw = cv2.inRange(ycrcb, np.array([55, 133, 80]), np.array([245, 175, 128]))
        contours, _ = cv2.findContours(raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        if contours and cv2.contourArea(contours[0]) > 10000:
            x, y, cw, ch = cv2.boundingRect(contours[0])
        else:
            x, y, cw, ch = int(w * 0.2), int(h * 0.2), int(w * 0.6), int(h * 0.6)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(mask, (int(x + cw * 0.5), int(y + ch * 0.44)), (int(cw * 0.28), int(ch * 0.32)), 0, 0, 360, 255, -1)
        ed = max(30.0, cw / 2.1)
        info["eye_dist"] = ed
        info["notes"].append("Yüz tespit edilemedi: yedek merkez maskesi kullanıldı, sonuçlar güvenilir olmayabilir.")
        skin_ok = cv2.inRange(ycrcb, SKIN_LO, SKIN_HI)
        roi = cv2.bitwise_and(mask, skin_ok)

        px = gray[roi > 0]
        if px.size > 100:
            thr = int(np.clip(np.median(px) * 0.55, 40, 95))
            dark = ((gray < thr) & (roi > 0)).astype(np.uint8) * 255
            roi = cv2.bitwise_and(roi, cv2.bitwise_not(cv2.dilate(dark, self._ellipse_kernel(7))))
            med_a = float(np.median(lab[..., 1][roi > 0]))
            mouth_box = np.zeros((h, w), dtype=np.uint8)
            cv2.ellipse(mouth_box, (int(x + cw * 0.5), int(y + ch * 0.72)),
                        (int(cw * 0.16), int(ch * 0.11)), 0, 0, 360, 255, -1)
            lip_like = ((mouth_box > 0) & (lab[..., 1] > med_a + 4.5)).astype(np.uint8) * 255
            lip_like = cv2.dilate(lip_like, self._ellipse_kernel(self._odd(0.06 * ed, 5)))
            roi = cv2.bitwise_and(roi, cv2.bitwise_not(lip_like))
        return self._finish_mask(roi, ed), info

    # ------------------------------------------------------------------ yüz derisi (ROI)
    def extract_anatomical_face_skin(self, img_bgr: np.ndarray):
        """
        Tüm yüz derisini bulur: YuNet kutusu ve landmark'larıyla baş eğikliğine (roll) ve dönüşüne (yaw)
        uyarlı yüz maskesi çizilir; göz, göz kapağı, kaş, dudak ve burun delikleri çıkarılır;
        saç/kıl/el temizliği uygulanır. Tüm bölge ayrımları yüz eksenlerine (u, v) göre yapılır.
        """
        h, w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        info = {"face_detected": False, "lower_face_analyzed": False, "beard_ratio": None,
                "notes": [], "face_box": None, "eye_dist": None, "brow_top_y": None, "forehead_mask": None}

        f = self._detect_face(img_bgr)
        if f is None:
            return self._fallback_skin(img_bgr, info)

        bx, by, bw, bh = int(f[0]), int(f[1]), int(f[2]), int(f[3])
        re = np.array([f[4], f[5]], np.float32)    # sağ göz (fotoğrafta sol)
        le = np.array([f[6], f[7]], np.float32)    # sol göz (fotoğrafta sağ)
        nose = np.array([f[8], f[9]], np.float32)
        rm = np.array([f[10], f[11]], np.float32)
        lm = np.array([f[12], f[13]], np.float32)
        eye_vec = le - re
        ed = max(30.0, float(np.linalg.norm(eye_vec)))
        info.update(face_detected=True, face_box=(bx, by, bw, bh), eye_dist=ed)

        u = eye_vec / (np.linalg.norm(eye_vec) + 1e-6)        # gözler hattı yönü
        v = np.array([-u[1], u[0]], np.float32)               # yüzün "aşağı" yönü
        angle = float(np.degrees(np.arctan2(u[1], u[0])))     # baş eğikliği
        eye_mid = (re + le) / 2.0
        mouth_mid = (rm + lm) / 2.0

        def pt(c, du, dv):
            p = c + (du * ed) * u + (dv * ed) * v
            return int(round(p[0])), int(round(p[1]))

        def ell(mask, center, ax, ay):
            cv2.ellipse(mask, center, (max(1, int(ax)), max(1, int(ay))), angle, 0, 360, 255, -1)

        # --- baş dönüşüne (yaw/pitch) ve eğikliğe (roll) uyarlı yüz maskesi
        # Dikey göz-ağız mesafesi baş yana dönünce küçülmez; ed kısaldığında gerçek yanak genişliğini korur.
        eye_to_mouth_px = max(ed * 0.7, float(np.dot(mouth_mid - eye_mid, v)))
        ed_yaw = min(1.55 * ed, max(ed, eye_to_mouth_px / 0.92))
        yaw_offset = float(np.dot(nose - eye_mid, u)) / ed  # (+) sağa dönük, (-) sola dönük

        # Eksen hizalı kutunun köşeleri eğik kafada yapay genişleme yapar; burun/yanak seviyesindeki kenarları kullan
        mid_y = float(np.clip(nose[1], by + 0.25 * bh, by + 0.75 * bh))
        left_edge = np.array([bx, mid_y], dtype=np.float32)
        right_edge = np.array([bx + bw, mid_y], dtype=np.float32)
        # Yan profilde görünür yanak, şakak ve çene hattını açıya duyarlı dışa genişlet
        yaw_boost_l = 1.0 + max(0.0, yaw_offset) * 0.45
        yaw_boost_r = 1.0 + max(0.0, -yaw_offset) * 0.45
        u_left = float(np.clip(-np.dot(left_edge - eye_mid, u) * yaw_boost_l, 0.85 * ed, 1.48 * ed_yaw))
        u_right = float(np.clip(np.dot(right_edge - eye_mid, u) * yaw_boost_r, 0.85 * ed, 1.48 * ed_yaw))

        mouth_v = eye_to_mouth_px / ed
        nose_v = float(np.dot(nose - eye_mid, v)) / ed
        top_v = -1.08
        bottom_probe = np.array([mouth_mid[0], by + bh], dtype=np.float32)
        box_bottom_v = float(np.dot(bottom_probe - eye_mid, v)) / ed
        # çene altı: yüz kutusu boyna taşabilir; ağızdan en fazla 0.64 ed aşağı
        bottom_v = max(min(box_bottom_v, mouth_v + 0.64), mouth_v + 0.52)

        # Yüz çokgeni: alın/şakak geniş, yanak ve çene hattı açıya göre genişletilmiş
        vv = np.linspace(top_v, bottom_v, 48)
        key_v = np.array([top_v, top_v + 0.22, -0.45, -0.10, 0.35, mouth_v, mouth_v + 0.28, bottom_v])
        key_r = np.array([0.55, 0.86, 1.00, 1.02, 0.96, 0.84, 0.68, 0.38])
        rr = np.interp(vv, key_v, key_r)
        left_pts = [pt(eye_mid, -(u_left / ed) * r, t) for r, t in zip(rr, vv)]
        right_pts = [pt(eye_mid, (u_right / ed) * r, t) for r, t in zip(rr, vv)]
        face_ellipse = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(face_ellipse, [np.array(left_pts + right_pts[::-1], dtype=np.int32)], 255)
        # Yan/açılı pozlarda görünür yanak/şakak sınırını kontrollü dilate et (saç/arka plan ten filtresiyle elenir)
        dilate_k = self._odd(0.035 * ed * (1.0 + min(0.6, abs(yaw_offset))), 3)
        face_ellipse = cv2.dilate(face_ellipse, self._ellipse_kernel(dilate_k))
        face_ellipse = (cv2.GaussianBlur(face_ellipse, (0, 0), max(1.0, 0.02 * ed)) > 127).astype(np.uint8) * 255

        # --- dışlanacak yapılar: gözler + üst göz kapağı, kaşlar, dudaklar, burun delikleri
        excl = np.zeros((h, w), dtype=np.uint8)
        for e in (re, le):
            ell(excl, pt(e, 0.0, -0.05), 0.42 * ed, 0.23 * ed)
        mw = max(10.0, float(np.linalg.norm(lm - rm)))
        mouth_c = pt(mouth_mid, 0.0, 0.03 * (mw / ed))
        mouth_core = np.zeros((h, w), dtype=np.uint8)
        ell(mouth_core, mouth_c, 0.52 * mw, 0.25 * mw)
        excl = cv2.bitwise_or(excl, mouth_core)
        ell(excl, pt(nose, 0.0, 0.05), 0.38 * ed, 0.17 * ed)

        # --- ten rengi doğrulaması (YCrCb + HSV birleşimi: saç/arka plan dışlanır, yanak/kulak çevresi deri korunur)
        ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        skin_ycrcb = cv2.inRange(ycrcb, SKIN_LO, SKIN_HI)
        skin_hsv = cv2.bitwise_or(
            cv2.inRange(hsv, np.array([0, 5, 40], dtype=np.uint8), np.array([32, 235, 255], dtype=np.uint8)),
            cv2.inRange(hsv, np.array([158, 5, 40], dtype=np.uint8), np.array([180, 235, 255], dtype=np.uint8)),
        )
        skin_ok = cv2.bitwise_and(skin_ycrcb, skin_hsv)
        skin_ok = cv2.morphologyEx(skin_ok, cv2.MORPH_CLOSE, self._ellipse_kernel(self._odd(0.06 * ed)))

        # --- renk destekli dudak sınırı temizliği: YALNIZCA dudak çekirdeğine bağlı dudak mukozası
        # (dudak çevresindeki perioral egzama/kızarıklık ve çene aknesi dışlanmaz!)
        lab_full = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        L_full = lab_full[..., 0]
        A_full = lab_full[..., 1]
        mouth_win = np.zeros((h, w), dtype=np.uint8)
        ell(mouth_win, mouth_c, 0.54 * mw, 0.34 * mw)
        cheek_ref_mask = (face_ellipse > 0) & (skin_ok > 0) & (excl == 0) & (mouth_win == 0)
        ref_mask = cheek_ref_mask if cheek_ref_mask.sum() > 200 else ((face_ellipse > 0) & (skin_ok > 0))
        ref_L = float(np.median(L_full[ref_mask])) if ref_mask.sum() > 50 else 128.0
        ref_A = float(np.median(A_full[ref_mask])) if ref_mask.sum() > 50 else 140.0
        if cheek_ref_mask.sum() > 200:
            lip_red = ((mouth_win > 0) & (
                (A_full > ref_A + 9.5)
                | ((A_full > ref_A + 6.5) & (L_full < ref_L * 0.94))
                | ((A_full > ref_A + 4.5) & (L_full < ref_L * 0.85))
            )).astype(np.uint8)
            lip_seed = cv2.bitwise_or(lip_red, (mouth_core > 0).astype(np.uint8))
            _, lab_lip = cv2.connectedComponents(lip_seed, connectivity=8)
            core_labels = np.unique(lab_lip[mouth_core > 0])
            core_labels = core_labels[core_labels > 0]
            lip_connected = np.isin(lab_lip, core_labels).astype(np.uint8) * 255
            if mw >= 65:
                lip_connected = cv2.dilate(lip_connected, self._ellipse_kernel(self._odd(0.025 * mw, 3)))
            excl = cv2.bitwise_or(excl, lip_connected)

        nostril_guard = np.zeros((h, w), dtype=np.uint8)
        ell(nostril_guard, pt(nose, 0.0, 0.05), 0.52 * ed, 0.25 * ed)
        info["nostril_guard"] = nostril_guard

        # --- kaş: yalnızca koyu kıl pikselleri (+ ince geometrik şerit) dışlanır; kaş ortası ve kaş üstü açık kalır
        brow_search = np.zeros((h, w), dtype=np.uint8)
        brow_geo = np.zeros((h, w), dtype=np.uint8)
        for e, out_shift in ((re, -0.11), (le, 0.11)):
            ell(brow_search, pt(e, out_shift, -0.36), 0.50 * ed, 0.17 * ed)
            ell(brow_geo, pt(e, out_shift, -0.36), 0.45 * ed, 0.08 * ed)
        brow_dark = ((L_full < ref_L * 0.60) & (A_full < ref_A + 7.0) & (brow_search > 0)).astype(np.uint8) * 255
        brow_dark = cv2.dilate(brow_dark, self._ellipse_kernel(self._odd(0.03 * ed, 3)))
        brow_all = cv2.bitwise_or(brow_dark, brow_geo)
        excl = cv2.bitwise_or(excl, brow_all)
        # Kaş kenarı kıl/gölge geçişinin yerel egzama tohumu veya sahte ben üretmesini engelle
        brow_guard = cv2.dilate(brow_all, self._ellipse_kernel(self._odd(0.08 * ed, 5)))
        info["nostril_guard"] = cv2.bitwise_or(nostril_guard, brow_guard)
        info["brow_guard"] = brow_guard

        roi = cv2.bitwise_and(face_ellipse, skin_ok)
        roi = cv2.bitwise_and(roi, cv2.bitwise_not(excl))

        # --- baş eğikliğine uyarlı yüz-dikey koordinat haritası (dv_map)
        ys_grid, xs_grid = np.mgrid[0:h, 0:w].astype(np.float32)
        dv_map = ((xs_grid - eye_mid[0]) * v[0] + (ys_grid - eye_mid[1]) * v[1]) / ed

        # --- alın: saç/kahkül temizliği (kaş hattının üstü, yüz eksenine göre!)
        info["brow_top_y"] = int(eye_mid[1] - 0.55 * ed)
        strip = (dv_map < -0.55) & (roi > 0)
        strip_px = gray[strip]
        if strip_px.size > 50:
            thr = max(45, int(float(np.median(strip_px)) * 0.68))
            hair = ((gray < thr) & strip).astype(np.uint8) * 255
            hair = cv2.dilate(hair, self._ellipse_kernel(self._odd(0.07 * ed, 5)))
            roi = cv2.bitwise_and(roi, cv2.bitwise_not(hair))

        roi_pre = roi.copy()    # sakal yoğunluğu, koyu piksel temizliğinden ÖNCE ölçülür
        # --- tüm yüz: çok koyu pikseller (kıl, el/kulak sınır gölgeleri); kompakt iç benler korunur
        px = gray[roi > 0]
        if px.size > 100:
            thr = int(np.clip(np.median(px) * 0.50, 35, 85))
            dark = ((gray < thr) & (roi > 0)).astype(np.uint8) * 255
            inner = cv2.erode(roi, self._ellipse_kernel(self._odd(0.05 * ed))) > 0
            n_d, lab_d, st_d, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
            max_spot = np.pi * (0.10 * ed) ** 2
            remove = np.zeros_like(dark)
            for i in range(1, n_d):
                area_d = st_d[i, cv2.CC_STAT_AREA]
                bw_d, bh_d = st_d[i, cv2.CC_STAT_WIDTH], st_d[i, cv2.CC_STAT_HEIGHT]
                x_d, y_d = st_d[i, cv2.CC_STAT_LEFT], st_d[i, cv2.CC_STAT_TOP]
                comp = (lab_d[y_d:y_d + bh_d, x_d:x_d + bw_d] == i)
                compact = area_d <= max_spot and max(bw_d, bh_d) / max(1, min(bw_d, bh_d)) <= 2.5
                interior = bool(np.all(inner[y_d:y_d + bh_d, x_d:x_d + bw_d][comp]))
                if not (compact and interior):
                    remove[y_d:y_d + bh_d, x_d:x_d + bw_d][comp] = 255
            roi = cv2.bitwise_and(roi, cv2.bitwise_not(cv2.dilate(remove, self._ellipse_kernel(5))))

        # --- yüzün ana bağlı bileşenlerini koru: her iki yanak, burun, çene ve alın tohumları
        # (Eğik/dönük fotoğrafta burun gölgesi sağ-sol yanağı ayırsa bile iki taraf da korunur; el/kulak elenir)
        roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN, self._ellipse_kernel(self._odd(0.03 * ed)))
        n_cc, labels_cc, stats_cc, _ = cv2.connectedComponentsWithStats(roi, connectivity=8)
        core_seed = np.zeros((h, w), dtype=np.uint8)
        ell(core_seed, pt(nose, 0.0, -0.05), 0.65 * ed, 0.50 * ed)
        ell(core_seed, pt(eye_mid, 0.0, -0.75), 0.50 * ed, 0.25 * ed)
        ell(core_seed, pt(eye_mid, -0.55, 0.40), 0.28 * ed, 0.30 * ed)
        ell(core_seed, pt(eye_mid, 0.55, 0.40), 0.28 * ed, 0.30 * ed)
        ell(core_seed, pt(mouth_mid, 0.0, 0.35), 0.35 * ed, 0.20 * ed)
        keep_face = np.zeros_like(roi)
        for i in range(1, n_cc):
            if stats_cc[i, cv2.CC_STAT_AREA] >= 0.02 * ed * ed:
                comp_i = (labels_cc == i)
                if np.any(comp_i & (core_seed > 0)):
                    keep_face[comp_i] = 255
        if np.any(keep_face):
            roi = keep_face

        # --- sakal kontrolü (çene/alt yüz; eğikliğe uyarlı dv_map ile)
        upper = (dv_map < nose_v) & (roi_pre > 0)
        ref_px = gray[upper]
        if ref_px.size < 100:
            ref_px = gray[roi_pre > 0]
        ref_median = float(np.median(ref_px)) if ref_px.size > 0 else 128.0

        chin_zone = (roi_pre > 0) & (dv_map >= max(nose_v + 0.18, mouth_v + 0.18))
        lower_zone = (roi > 0) & (dv_map >= nose_v + 0.12)
        beard_thresh = int(ref_median * 0.64)
        a_chan = lab_full[..., 1]
        a_ref = float(np.median(a_chan[roi_pre > 0])) if np.any(roi_pre > 0) else 140.0
        not_red = a_chan < a_ref + 3.0
        beard_raw = ((gray < beard_thresh) & chin_zone & not_red).astype(np.uint8) * 255
        beard_closed = cv2.morphologyEx(beard_raw, cv2.MORPH_CLOSE, self._ellipse_kernel(3))
        zone_area = max(1, int(chin_zone.sum()))
        beard_ratio = float(np.sum((beard_closed > 0) & chin_zone)) / zone_area if chin_zone.sum() > 50 else 0.0
        info["beard_ratio"] = round(beard_ratio, 3)
        if DEBUG:
            print(f"[SkinAnalyzer] ed={ed:.0f}px ref_median={ref_median:.1f} beard_thresh={beard_thresh} beard_ratio={beard_ratio:.2f}")

        if beard_ratio >= BEARD_HEAVY_RATIO:
            roi[lower_zone] = 0
            info["notes"].append("Yoğun sakal tespit edildi: çene / alt yüz analiz dışı bırakıldı (altındaki cilt görülemiyor).")
        else:
            if beard_ratio >= BEARD_LIGHT_RATIO:
                lower_dark = ((gray < beard_thresh) & lower_zone & not_red).astype(np.uint8) * 255
                n_c, lab_c, st_c, _ = cv2.connectedComponentsWithStats(lower_dark, connectivity=8)
                max_hair = max(6.0, np.pi * (0.015 * ed) ** 2)
                hair_only = np.zeros_like(lower_dark)
                for i in range(1, n_c):
                    if st_c[i, cv2.CC_STAT_AREA] <= max_hair:
                        hair_only[lab_c == i] = 255
                roi = cv2.bitwise_and(roi, cv2.bitwise_not(cv2.dilate(hair_only, self._ellipse_kernel(3))))
                info["notes"].append("Seyrek sakal / kıl tespit edildi: kıllı pikseller çıkarılarak çene analize dahil edildi.")
            info["lower_face_analyzed"] = True

        final_mask = self._finish_mask(roi, ed)
        info["forehead_mask"] = ((final_mask > 0) & (dv_map < -0.52)).astype(np.uint8) * 255
        return final_mask, info

    # ------------------------------------------------------------------ leke / kızarıklık tespiti
    def detect_blemishes(self, img_bgr: np.ndarray, pure_skin_mask: np.ndarray,
                         ed=None, nostril_guard=None, brow_guard=None):
        """
        Renk eşikleme tabanlı, maskeli arka plan ve 8-yönlü tepe doğrulamalı tespit:
        1. Kızarıklık odakları (akne benzeri, küçük): maskeli DoG a* + yönlü kontrast doğrulaması.
        2. Yaygın kızarıklık bölgeleri (büyük): düzleştirilmiş a* medyan tabandan belirgin yüksekse kontur çizilir.
        3. Koyu pigment / ben / güneş lekesi: maskeli DoG L* + bileşen bazlı ben/egzama ayrımı.
        """
        h, w = img_bgr.shape[:2]
        skin = pure_skin_mask > 0
        pure_pixels = int(np.sum(skin))
        empty = {"blemish_count": 0, "eczema_count": 0, "pigment_count": 0, "mole_count": 0,
                 "blemish_area_ratio": 0.0, "blemish_score": 0.0, "items": []}
        if pure_pixels < 300:
            return empty
        if not ed:
            ed = max(30.0, 0.25 * min(h, w))

        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
        # Eritem indeksi: gerçek iltihabi kızarıklıkta a* belirgin artarken b* (sıcak sarı ton) az değişir;
        # sağlıklı sıcak/bronz ten ise her ikisinde yüksek olduğu için ayrılır.
        ery = A - 0.7 * B

        skin_in = cv2.erode(pure_skin_mask, self._ellipse_kernel(self._odd(EDGE_MARGIN * ed))) > 0
        if int(skin_in.sum()) < 300:
            skin_in = skin

        skin_f = skin.astype(np.float32)

        def mblur(feature, sigma):
            """Maskeli (normalize) bulanıklık: yalnızca cilt pikselleri katılır; dudak/saç/giysi karışmaz."""
            num = cv2.GaussianBlur(feature * skin_f, (0, 0), sigma)
            den = cv2.GaussianBlur(skin_f, (0, 0), sigma)
            return num / (den + 1e-6)

        def zscore(feature):
            vals = feature[skin_in]
            med = float(np.median(vals))
            mad = 1.4826 * float(np.median(np.abs(vals - med))) + 1e-3
            return (feature - med) / mad

        s_small = max(0.5, 0.008 * ed)
        s_large = max(2.2, 0.050 * ed)
        dog_a = mblur(A, s_small) - mblur(A, s_large)
        z_a = zscore(dog_a)
        red_bin = hysteresis((z_a > RED_Z) & (dog_a > RED_MIN_DELTA) & skin_in,
                             (z_a > RED_Z * HYST_RATIO) & (dog_a > RED_MIN_DELTA * HYST_RATIO) & skin_in)

        L_bg = mblur(L, s_large)
        dog_l = L_bg - mblur(L, s_small)
        z_l = zscore(dog_l)
        dark_bin = hysteresis((z_l > DARK_Z) & (dog_l > DARK_MIN_DELTA) & skin_in,
                              (z_l > DARK_Z * HYST_RATIO) & (dog_l > DARK_MIN_DELTA * HYST_RATIO) & skin_in)

        # Bileşen (obje) bazlı kahverengi ben ayrımı: piksel bazlı ayırmak benin etrafında sahte kırmızı halka bırakır;
        # çekirdeğinde parlaklık düşüşü kırmızılığa baskın olan bütün bileşen pigment (ben) sınıfına taşınır.
        # Gerçek kırmızı akne/eritem odakları (kırmızılık artışı baskın) ise kırmızı sınıfta kalır.
        red_u8 = red_bin.astype(np.uint8) * 255
        dark_u8 = dark_bin.astype(np.uint8) * 255

        # --- Yaygın ve bölgesel egzama plakları:
        # 1) Global eritem indeksi (ery_rel): geniş yanak/burun egzama ve rosacea alanlarını yakalar (min 0.075 ed^2).
        # 2) Yerel eritem + pullu/pürüzlü doku (ery_loc & a_loc & hp_sm): ışık farkına rağmen alın, kaş ortası
        #    ve dudak çevresi (perioral) egzama plaklarını yakalar (min 0.018 ed^2); pürüzsüz sağlıklı deriyi eler.
        skin_diff = cv2.erode(pure_skin_mask, self._ellipse_kernel(self._odd(0.025 * ed))) > 0
        skin_seed = cv2.erode(pure_skin_mask, self._ellipse_kernel(self._odd(0.055 * ed))) > 0
        if int(skin_diff.sum()) < 300:
            skin_diff = skin
        if int(skin_seed.sum()) < 300:
            skin_seed = skin_in
        s_diff = max(2.0, 0.04 * ed)
        ery_sm = mblur(ery, s_diff)
        ery_base = float(np.percentile(ery_sm[skin_in], 20))
        ery_rel = ery_sm - ery_base

        s_loc_in = max(1.5, 0.025 * ed)
        s_loc_bg = max(5.0, 0.18 * ed)
        ery_loc = mblur(ery, s_loc_in) - mblur(ery, s_loc_bg)
        a_loc = mblur(A, s_loc_in) - mblur(A, s_loc_bg)

        hp_l = np.abs(L - mblur(L, max(1.5, 0.02 * ed)))
        hp_sm = mblur(hp_l, max(2.0, 0.03 * ed))
        hp_med = float(np.median(hp_sm[skin_in])) if np.any(skin_in) else 2.0

        not_nostril = (nostril_guard == 0) if nostril_guard is not None else np.ones((h, w), dtype=bool)
        local_strong = (
            ((ery_loc > 2.6) & (a_loc > 2.3) & (hp_sm > hp_med * 1.35))
            | ((ery_loc > 3.4) & (a_loc > 2.6) & (hp_sm > hp_med * 1.15))
            | ((ery_loc > 2.0) & (a_loc > 2.0) & (hp_sm > hp_med * 1.80))
        ) & skin_seed & not_nostril
        local_weak = (ery_loc > 1.4) & (a_loc > 1.3) & (hp_sm > hp_med * 1.10) & skin_diff & not_nostril

        global_bin = hysteresis((ery_rel > 7.2) & skin_in, (ery_rel > 5.0) & skin_in)
        local_bin = hysteresis(local_strong, local_weak)

        global_u8 = cv2.morphologyEx(global_bin.astype(np.uint8) * 255, cv2.MORPH_OPEN,
                                     self._ellipse_kernel(self._odd(0.03 * ed)))
        local_u8 = cv2.morphologyEx(local_bin.astype(np.uint8) * 255, cv2.MORPH_OPEN,
                                    self._ellipse_kernel(self._odd(0.015 * ed)))

        # Küçük pürüzsüz global gürültüyü ele (burun kanadı kıvrımı vb.), geniş/düzensiz plakları Egzema/Eritem olarak tut
        diffuse_u8 = np.zeros((h, w), dtype=np.uint8)
        g_cnts, _ = cv2.findContours(global_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in g_cnts:
            area = float(cv2.contourArea(cnt))
            perim = float(cv2.arcLength(cnt, True)) + 1e-6
            circularity = (4.0 * np.pi * area) / (perim * perim)
            if area >= 0.075 * ed * ed:
                cv2.drawContours(diffuse_u8, [cnt], -1, 255, -1)
            elif area >= 0.045 * ed * ed and circularity < 0.48:
                cnt_m = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(cnt_m, [cnt], -1, 255, -1)
                if np.all(not_nostril[cnt_m > 0]):
                    cv2.drawContours(diffuse_u8, [cnt], -1, 255, -1)
        l_cnts, _ = cv2.findContours(local_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        med_L_skin = float(np.median(L[skin_in])) if np.any(skin_in) else 128.0
        for cnt in l_cnts:
            if cv2.contourArea(cnt) >= 0.012 * ed * ed:
                # Maske kenarına yapışık ince şeritleri (kaş/dudak/çene sınırı) ele
                if len(cnt) >= 5:
                    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
                    if min(rw, rh) > 0 and max(rw, rh) / min(rw, rh) > 2.8:
                        continue
                cnt_m = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(cnt_m, [cnt], -1, 255, -1)
                # Kaş kılı kenarındaki koyu gölge geçişlerini egzama sayma
                if float(np.percentile(L[cnt_m > 0], 20)) < med_L_skin * 0.72:
                    continue
                if float(np.percentile(ery_rel[cnt_m > 0], 90)) >= 2.0:
                    cv2.drawContours(diffuse_u8, [cnt], -1, 255, -1)

        # Egzama/yaygın kızarıklık olan bölgelerde (ve pullanma sınırında) ve kaş kılı sınırında sivilce/ben aranmaz
        in_diffuse = cv2.dilate(diffuse_u8, self._ellipse_kernel(self._odd(0.08 * ed, 5))) > 0
        red_u8[in_diffuse] = 0
        dark_u8[in_diffuse] = 0
        if brow_guard is not None:
            in_brow = brow_guard > 0
            red_u8[in_brow] = 0
            dark_u8[in_brow] = 0

        items = []

        # --- yaygın kızarıklık / egzama plakları (kırmızı kontur)
        d_cnts, _ = cv2.findContours(diffuse_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in d_cnts:
            area = float(cv2.contourArea(cnt))
            if area >= 0.012 * ed * ed:
                (cx, cy), r = cv2.minEnclosingCircle(cnt)
                items.append({"kind": "diffuse", "contour": cnt, "center": (int(cx), int(cy)), "radius": int(r),
                              "is_eczema": True, "area": area, "type": "Egzema / Eritem"})

        diffuse_init = [i for i in items if i["kind"] == "diffuse"]
        diffuse_pct_init = 100.0 * sum(i["area"] for i in diffuse_init) / pure_pixels
        heavy_eczema_face = (len(diffuse_init) >= 4 and diffuse_pct_init >= 10.0) or (diffuse_pct_init >= 18.0)

        sigma_peak = min(1.0, max(0.4, ed / 100.0))
        L1 = cv2.GaussianBlur(L, (0, 0), sigma_peak)
        A1 = cv2.GaussianBlur(A, (0, 0), sigma_peak)
        S_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32)
        halo_a = mblur(A, max(1.5, 0.025 * ed)) - mblur(A, max(4.0, 0.08 * ed))
        dist_edge = cv2.distanceTransform(pure_skin_mask, cv2.DIST_L2, 5)
        angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)

        def blob_items(binary_u8, a_min, a_max, kind, is_red, label):
            out = []
            n, lab_img, stats, cents = cv2.connectedComponentsWithStats(binary_u8, connectivity=8)
            for i in range(1, n):
                area = float(stats[i, cv2.CC_STAT_AREA])
                if area < a_min or area > a_max:
                    continue
                x, y, bw, bh = (int(stats[i, k]) for k in range(4))
                if max(bw, bh) / max(1, min(bw, bh)) > 2.8:
                    continue
                comp_full = (lab_img == i).astype(np.uint8)
                pts_rc = np.column_stack(np.where(comp_full > 0))[:, ::-1].astype(np.float32)
                if len(pts_rc) >= 5:
                    (_, _), (rw, rh), _ = cv2.minAreaRect(pts_rc)
                    if min(rw, rh) > 0 and max(rw, rh) / min(rw, rh) > 2.6:
                        continue
                if area >= 25:
                    comp = (lab_img[y:y + bh, x:x + bw] == i).astype(np.uint8)
                    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if not cnts:
                        continue
                    cnt = max(cnts, key=cv2.contourArea)
                    c_area = float(cv2.contourArea(cnt))
                    hull_area = float(cv2.contourArea(cv2.convexHull(cnt))) + 1e-6
                    perim = float(cv2.arcLength(cnt, True)) + 1e-6
                    circularity = (4.0 * np.pi * c_area) / (perim * perim)
                    if c_area / hull_area < 0.55 or circularity < 0.42:
                        continue

                cx, cy = int(cents[i][0]), int(cents[i][1])
                d_edge_ed = float(dist_edge[cy, cx]) / ed
                # Saç/çene/kulak sınırına çok yakın kenar gölgelerini ele (yaygın egzamalı yüzde daha sıkı)
                if d_edge_ed < (0.12 if heavy_eczema_face else 0.075):
                    continue

                r_ray_min = max(2, int(round(np.sqrt(area / np.pi))) + 1)
                r_ray_max = max(r_ray_min + 2, int(round(0.075 * ed)))
                dir_diffs = []
                l_diffs = []
                for th in angles:
                    ray_vals = []
                    ray_l = []
                    for r in range(r_ray_min, r_ray_max + 1):
                        rx_i = int(round(cx + r * np.cos(th)))
                        ry_i = int(round(cy + r * np.sin(th)))
                        if 0 <= ry_i < h and 0 <= rx_i < w and skin[ry_i, rx_i]:
                            ray_vals.append(A1[ry_i, rx_i] if is_red else L1[ry_i, rx_i])
                            ray_l.append(L1[ry_i, rx_i])
                    if ray_vals:
                        diff = (A1[cy, cx] - min(ray_vals)) if is_red else (max(ray_vals) - L1[cy, cx])
                        dir_diffs.append(diff)
                        l_diffs.append(max(ray_l) - L1[cy, cx])
                if len(dir_diffs) < 6:
                    continue
                dir_diffs.sort()
                # 8 yönden en az 6'sında çevreye göre belirgin kontrast (yan yana kümelenmiş sivilceleri korur)
                check_idx = min(2, len(dir_diffs) - 1)
                red_thr = 6.2 if heavy_eczema_face else 3.5
                dark_thr = 19.0 if heavy_eczema_face else 12.5
                if dir_diffs[check_idx] < (red_thr if is_red else dark_thr):
                    continue

                r_c = max(1, int(round(np.sqrt(area / np.pi) * 0.5)))
                p_y0, p_y1 = max(0, cy - r_c), min(h, cy + r_c + 1)
                p_x0, p_x1 = max(0, cx - r_c), min(w, cx + r_c + 1)
                core_L10 = float(np.percentile(L[p_y0:p_y1, p_x0:p_x1], 10))
                ha_val = float(halo_a[cy, cx])
                local_L_drop = float(L_bg[cy, cx] - core_L10)
                da_val = float(dog_a[cy, cx])

                # Gözenek / hafif doku gölgelerini ele (ne yeterince kızarık ne yeterince koyu)
                if is_red and da_val < 3.6 and local_L_drop < 22.0:
                    continue
                if (not is_red) and local_L_drop < 22.0:
                    continue

                # Ben (nevüs): yerel çevreye göre derin koyu melanin çekirdeği (L10<=124 & drop>=26)
                # VEYA güçlü koyu kahverengi (L10<=132 & drop>=38 & halo_a<2.5)
                # VEYA kızarıklık halosuz koyu pigment noktası (halo_a < 0.0 & L10 <= 155 & drop>=28).
                # Sınır gölgesindeki noktalar (d_edge < 0.095 ed) ben sayılmaz (çok koyu L10<=115 & drop>=28 hariç).
                is_mole = (
                    (core_L10 <= 124.0 and local_L_drop >= 26.0 and ha_val < 4.0)
                    or (core_L10 <= 132.0 and local_L_drop >= 38.0 and ha_val < 2.5)
                    or (core_L10 <= 155.0 and ha_val < 0.0 and local_L_drop >= 28.0)
                ) and (d_edge_ed >= 0.095 or (core_L10 <= 115.0 and local_L_drop >= 28.0))
                if is_mole and not heavy_eczema_face:
                    item_kind, item_label = "mole", "Ben"
                else:
                    if heavy_eczema_face:
                        continue
                    item_kind, item_label = "acne", "Akne / Sivilce"

                radius = int(np.clip(np.sqrt(area / np.pi) + 3, 4, 0.12 * ed))
                out.append({"kind": item_kind, "center": (cx, cy), "radius": radius,
                            "is_eczema": False, "area": area, "type": item_label,
                            "_cL10": core_L10, "_Ldrop": local_L_drop, "_ha": ha_val})
            return out

        a_min = max(MIN_SPOT_AREA, np.pi * (0.013 * ed) ** 2)
        red_spots = blob_items(red_u8, a_min, np.pi * (0.12 * ed) ** 2, "acne", True, "Akne / Sivilce")
        dark_spots = blob_items(dark_u8, a_min, np.pi * (0.12 * ed) ** 2, "mole", False, "Ben")
        merged_spots = list(red_spots)
        min_dist_sq = (0.055 * ed) ** 2
        for ds in dark_spots:
            dx0, dy0 = ds["center"]
            if not any((dx0 - rs["center"][0]) ** 2 + (dy0 - rs["center"][1]) ** 2 < min_dist_sq for rs in merged_spots):
                merged_spots.append(ds)

        # Yüz-düzeyi tutarlılık:
        # 1) Aktif akne yüzünde (çoklu sivilce, neredeyse hiç ben yok) gölgede kalmış 1-2 sivilce ben sayılmaz.
        # 2) Çoklu ben yüzünde (egzamasız, baskın benler) açık kahverengi benler sivilce sayılmaz.
        n_acne_pre = sum(1 for s in merged_spots if s["kind"] == "acne")
        n_mole_pre = sum(1 for s in merged_spots if s["kind"] == "mole")
        if n_acne_pre >= 6 and n_mole_pre <= 2:
            for s in merged_spots:
                if s["kind"] == "mole" and s.get("_cL10", 0.0) > 95.0:
                    s["kind"], s["type"] = "acne", "Akne / Sivilce"
        elif n_mole_pre >= 5 and n_mole_pre >= 2 * max(1, n_acne_pre) and len(diffuse_init) <= 1:
            for s in merged_spots:
                if s["kind"] == "acne" and s.get("_Ldrop", 0.0) >= 22.0:
                    s["kind"], s["type"] = "mole", "Ben"

        for s in merged_spots:
            s.pop("_cL10", None)
            s.pop("_Ldrop", None)
            s.pop("_ha", None)
        items += merged_spots

        diffuse = [i for i in items if i["kind"] == "diffuse"]
        acne_spots = [i for i in items if i["kind"] == "acne"]
        moles = [i for i in items if i["kind"] == "mole"]
        # Benler (nevüs) cilt hastalığı değildir; yoğunluk ve şiddet hesabında akne + egzama baz alınır
        clinical_items = diffuse + acne_spots
        total_area = sum(i["area"] for i in clinical_items)
        diffuse_pct = 100.0 * sum(i["area"] for i in diffuse) / pure_pixels
        score = len(acne_spots) * 2.5 + len(diffuse) * 6.0 + min(45.0, diffuse_pct * 1.1)

        return {
            "blemish_count": len(items),
            "eczema_count": len(diffuse),
            "pigment_count": len(acne_spots),
            "mole_count": len(moles),
            "blemish_area_ratio": round(min(100.0, 100.0 * total_area / pure_pixels), 3),
            "blemish_score": min(100.0, round(score, 1)),
            "items": items
        }

    # ------------------------------------------------------------------ kırışıklık ve pürüzsüzlük (GLCM)
    def analyze_wrinkles_glcm(self, img_bgr: np.ndarray, pure_skin_mask: np.ndarray,
                              forehead_bottom_y=None, forehead_mask=None, blemish_res=None):
        """
        GLCM (Haralick) ile alın kırışıklığı ve tüm yüz ROI doku pürüzsüzlüğü analizi.
        Pürüzsüzlük (%) skoru normalize edilmiş GLCM Kontrast + Entropi + lezyon yoğunluğuna göre kalibre edilir.
        """
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        def _extract_patch(mask_bool):
            ys, xs = np.where(mask_bool)
            y0, y1 = int(ys.min()), int(ys.max())
            x0, x1 = int(xs.min()), int(xs.max())
            crop = gray[y0:y1 + 1, x0:x1 + 1].astype(np.float32)
            m = mask_bool[y0:y1 + 1, x0:x1 + 1].astype(np.float32)
            k = self._odd(max(crop.shape) * 0.15, 5)
            num = cv2.GaussianBlur(crop * m, (k, k), 0)
            den = cv2.GaussianBlur(m, (k, k), 0) + 1e-6
            filled = np.where(m > 0, crop, num / den)
            return cv2.resize(np.clip(filled, 0, 255).astype(np.uint8), (128, 128))

        def _glcm_stats(patch_u8):
            q = (patch_u8 // 16).astype(np.uint8)
            if SKIMAGE_AVAILABLE:
                glcm = graycomatrix(
                    q,
                    distances=[1],
                    angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                    levels=16,
                    symmetric=True,
                    normed=True
                )
                c = float(graycoprops(glcm, 'contrast').mean())
                h_val = float(graycoprops(glcm, 'homogeneity').mean())
                e_val = float(graycoprops(glcm, 'energy').mean())
                nz = glcm[glcm > 0]
                ent = float(-np.sum(nz * np.log2(nz)) / glcm.shape[3])
                return c, h_val, e_val, ent
            res = _numpy_glcm_features(q, levels=16)
            return res["contrast"], res["homogeneity"], res["energy"], res["entropy"]

        roi_gray = None
        target_mask = None
        if forehead_mask is not None and np.sum(forehead_mask > 0) >= 200:
            target_mask = forehead_mask > 0
        else:
            ys, _ = np.where(pure_skin_mask > 0)
            if len(ys) >= 200:
                y_lim = forehead_bottom_y if forehead_bottom_y else int(ys.min() + (ys.max() - ys.min()) * 0.40)
                rows_idx = np.arange(gray.shape[0])[:, None]
                cand = (pure_skin_mask > 0) & (rows_idx < y_lim)
                if int(cand.sum()) >= 200:
                    target_mask = cand

        if target_mask is not None:
            roi_gray = _extract_patch(target_mask)
        if roi_gray is None:
            roi_gray = cv2.resize(gray, (128, 128))

        contrast, homogeneity, energy, entropy = _glcm_stats(roi_gray)

        # Tüm yüz ROI üzerinde doku pürüzlülüğü (yanak/çene lezyonları da pürüzsüzlüğe yansır)
        if np.sum(pure_skin_mask > 0) >= 300:
            full_patch = _extract_patch(pure_skin_mask > 0)
            f_contrast, _, _, f_entropy = _glcm_stats(full_patch)
            f_edges = cv2.Canny(full_patch, 40, 110)
            f_edge_density = float(np.sum(f_edges > 0) / (f_edges.shape[0] * f_edges.shape[1]))
        else:
            f_contrast, f_entropy = contrast, entropy
            f_edge_density = 0.0

        edges = cv2.Canny(roi_gray, 40, 110)
        edge_density = float(np.sum(edges > 0) / (edges.shape[0] * edges.shape[1]))

        wrinkle_score = min(100.0, max(0.0, round((contrast * 14.0) + (edge_density * 65.0), 1)))

        # Pürüzsüzlük (%) kalibrasyonu: normalize GLCM Kontrast + Entropi + kenar yoğunluğu + lezyon yoğunluğu
        contrast_norm = min(1.0, max(contrast, f_contrast) / 2.2)
        entropy_norm = min(1.0, max(0.0, (max(entropy, f_entropy) - 3.2) / 3.8))
        edge_norm = min(1.0, max(edge_density, f_edge_density) / 0.18)
        texture_roughness = 0.40 * contrast_norm + 0.40 * entropy_norm + 0.20 * edge_norm

        lesion_penalty = 0.0
        if blemish_res:
            lesion_penalty = min(
                35.0,
                blemish_res.get("blemish_area_ratio", 0.0) * 0.65
                + blemish_res.get("eczema_count", 0) * 2.5
                + blemish_res.get("pigment_count", 0) * 0.8,
            )

        smoothness_score = min(96.0, max(15.0, round((1.0 - texture_roughness * 0.35) * 95.0 - lesion_penalty, 1)))

        return {
            "glcm_contrast": round(contrast, 3),
            "glcm_homogeneity": round(homogeneity, 3),
            "glcm_energy": round(energy, 3),
            "glcm_entropy": round(entropy, 3),
            "wrinkle_score": wrinkle_score,
            "texture_smoothness_score": smoothness_score
        }

    # ------------------------------------------------------------------ işaretli harita
    def generate_annotated_image(self, img_bgr: np.ndarray, blemish_items, pure_skin_mask: np.ndarray) -> str:
        """
        Yeşil: analiz edilen cilt (ROI).
        Kırmızı kontur: Egzema / Eritem (yaygın/düzensiz kızarıklık plağı).
        Altın halka: Akne / Sivilce (küçük kırmızı odak).
        Mor halka: Ben (nevüs / koyu pigment odağı).
        """
        output = img_bgr.copy()
        skin_pts = pure_skin_mask > 0

        if np.sum(skin_pts) > 0:
            overlay_color = np.array([60, 240, 40], dtype=np.float32)
            blended = output[skin_pts].astype(np.float32) * 0.80 + overlay_color * 0.20
            output[skin_pts] = np.clip(blended, 0, 255).astype(np.uint8)
            contours, _ = cv2.findContours(pure_skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(output, contours, -1, (20, 255, 60), 2, cv2.LINE_AA)

        for item in blemish_items:
            kind = item.get("kind")
            if kind == "diffuse":
                cv2.drawContours(output, [item["contour"]], -1, (30, 30, 245), 2, cv2.LINE_AA)
                continue
            cx, cy = item["center"]
            r = item["radius"]
            if kind == "mole":
                cv2.circle(output, (cx, cy), r, (220, 60, 190), 2, cv2.LINE_AA)
                cv2.circle(output, (cx, cy), 1, (235, 80, 210), -1, cv2.LINE_AA)
            else:
                cv2.circle(output, (cx, cy), r, (0, 160, 255), 2, cv2.LINE_AA)
                cv2.circle(output, (cx, cy), 1, (0, 180, 255), -1, cv2.LINE_AA)

        _, buffer = cv2.imencode('.jpg', output, [cv2.IMWRITE_JPEG_QUALITY, 88])
        base64_str = base64.b64encode(buffer).decode('utf-8')
        return f"data:image/jpeg;base64,{base64_str}"

    def run_cnn(self, img_bgr: np.ndarray, region_info: dict) -> dict:
        """Yüzü kırpıp tüm CNN modellerinden geçirir. Model yoksa/yüz yoksa nedenini bildirir."""
        if not self.cnn.available:
            note = "CNN modeli henüz yüklenmedi."
            if self.cnn.errors:
                note += " " + " ".join(self.cnn.errors)
            return {
                "available": False,
                "note": note,
                "score_penalty": 0.0,
                "models": {}
            }
        box = region_info.get("face_box")
        if box is None:
            return {
                "available": True,
                "note": "Yüz tespit edilemedi; CNN analizi atlandı.",
                "score_penalty": 0.0,
                "models": {}
            }
        crop256 = resize_square(square_crop(img_bgr, box))
        return {
            "available": True,
            "note": "",
            "score_penalty": 0.0,
            "models": self.cnn.predict_all(crop256)
        }

    def analyze(self, image_bytes: bytes) -> dict:
        """Tüm analiz adımlarını birleştiren ana metot."""
        img_bgr = self.decode_image(image_bytes)

        # 1. Anatomik Çokgen Yüz Derisi Maskesi (YuNet DNN Landmark Destekli, çene dahil)
        pure_skin_mask, region_info = self.extract_anatomical_face_skin(img_bgr)
        if DEBUG:
            cv2.imwrite("debug_mask.png", pure_skin_mask)

        # 2. Leke & Egzema Analizi
        blemish_res = self.detect_blemishes(
            img_bgr, pure_skin_mask, region_info.get("eye_dist"),
            region_info.get("nostril_guard"), region_info.get("brow_guard")
        )

        # 3. Kırışıklık ve Doku Analizi
        texture_res = self.analyze_wrinkles_glcm(
            img_bgr, pure_skin_mask, region_info.get("brow_top_y"), region_info.get("forehead_mask"), blemish_res
        )

        # 3b. CNN (derin öğrenme) sınıflandırması
        cnn_res = self.run_cnn(img_bgr, region_info)

        # 4. Genel Cilt Sağlık Puanı (klasik analiz) + CNN ile hibrit düzeltme
        classical_score = max(0.0, min(100.0, round(
            100.0 - (blemish_res["blemish_score"] * 0.65 + texture_res["wrinkle_score"] * 0.35), 1
        )))
        cnn_penalty = 0.0
        cnn_sentence = ""
        cond = cnn_res["models"].get("condition")
        if cond and "label" in cond:
            if cond["label"].lower() not in CNN_HEALTHY_LABELS and cond["confidence"] >= CNN_MIN_CONFIDENCE:
                cnn_penalty = round(CNN_MAX_PENALTY * cond["confidence"], 1)
                cnn_sentence = (f" CNN modeli '{cond['label_display']}' tespit etti "
                                f"(güven %{round(cond['confidence'] * 100)}).")
        cnn_res["score_penalty"] = cnn_penalty
        health_score = max(0.0, round(classical_score - cnn_penalty, 1))

        # 5. Klinik Durum Değerlendirmesi
        if health_score >= 85:
            status_text = "Çok İyi: Cilt dokusu dengeli ve homojen; sivilce ve kızarıklık yoğunluğu minimum seviyede."
        elif health_score >= 65:
            status_text = "İyi / Normal: Cilt genel olarak dengeli; hafif bölgesel kızarıklık veya sınırlı sivilce odakları mevcut."
        else:
            status_text = "Bakım Gerektirir: Belirgin sivilce odakları veya yaygın kızarıklık/egzama yoğunluğu tespit edildi."
        status_text += cnn_sentence

        # 6. Görünür Medikal Yeşil Teşhis Haritası
        annotated_b64 = self.generate_annotated_image(img_bgr, blemish_res["items"], pure_skin_mask)

        return {
            "status": "success",
            "overall_health_score": health_score,
            "status_evaluation": status_text,
            "blemish_analysis": {
                "detected_spots_count": blemish_res["blemish_count"],
                "eczema_redness_count": blemish_res["eczema_count"],
                "pigment_spots_count": blemish_res["pigment_count"],
                "mole_count": blemish_res["mole_count"],
                "blemish_density_percentage": blemish_res["blemish_area_ratio"],
                "blemish_severity_score": blemish_res["blemish_score"]
            },
            "texture_and_wrinkle_analysis": {
                "wrinkle_score": texture_res["wrinkle_score"],
                "smoothness_score": texture_res["texture_smoothness_score"],
                "haralick_contrast": texture_res["glcm_contrast"],
                "haralick_homogeneity": texture_res["glcm_homogeneity"],
                "haralick_energy": texture_res["glcm_energy"]
            },
            "region_info": {
                "face_detected": region_info["face_detected"],
                "lower_face_analyzed": region_info["lower_face_analyzed"],
                "beard_ratio": region_info["beard_ratio"],
                "notes": region_info["notes"]
            },
            "cnn_analysis": cnn_res,
            "annotated_image_base64": annotated_b64
        }