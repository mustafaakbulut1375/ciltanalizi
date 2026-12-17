"""
Hızlı Test Betiği:
Sentetik bir yüz ve leke/doku görseli oluşturup analyzer.py motorunu doğrular.
Çalıştırmak için: python test_local.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

from analyzer import SkinAnalyzer


def _build_synthetic_face() -> np.ndarray:
    """YuNet veya fallback ile test edilebilecek yüz ve lezyon örneği oluşturur."""
    img = np.full((600, 600, 3), (215, 215, 215), dtype=np.uint8)

    # Ten rengi yüz elipsi (YCrCb aralığına uygun BGR)
    cv2.ellipse(img, (300, 300), (155, 205), 0, 0, 360, (165, 192, 232), -1)

    # Gözler ve kaşlar
    cv2.ellipse(img, (240, 245), (22, 11), 0, 0, 360, (245, 245, 245), -1)
    cv2.ellipse(img, (360, 245), (22, 11), 0, 0, 360, (245, 245, 245), -1)
    cv2.circle(img, (240, 245), 9, (45, 45, 55), -1)
    cv2.circle(img, (360, 245), 9, (45, 45, 55), -1)
    cv2.ellipse(img, (240, 215), (30, 6), 0, 0, 360, (55, 45, 40), -1)
    cv2.ellipse(img, (360, 215), (30, 6), 0, 0, 360, (55, 45, 40), -1)

    # Burun gölgesi ve dudaklar
    cv2.line(img, (300, 248), (300, 322), (148, 175, 212), 4)
    cv2.ellipse(img, (300, 382), (40, 12), 0, 0, 360, (125, 130, 195), -1)

    # Yüzün farklı bölgelerine sentetik leke ve kızarıklık (alın, şakak, yanak, çene)
    cv2.circle(img, (275, 155), 7, (75, 105, 135), -1)    # Alın koyu leke
    cv2.circle(img, (195, 275), 8, (140, 150, 245), -1)   # Sağ şakak/yanak kızarıklık
    cv2.circle(img, (380, 320), 7, (75, 105, 135), -1)    # Sol yanak koyu leke
    cv2.circle(img, (300, 445), 8, (140, 150, 245), -1)   # Çene kızarıklık

    # İnce kırışıklık çizgileri (alın ve göz kenarı)
    cv2.line(img, (230, 135), (370, 138), (135, 165, 205), 1)
    cv2.line(img, (240, 150), (360, 152), (135, 165, 205), 1)

    return img


def run_test():
    print("Sentetik tam-yüz test görseli oluşturuluyor...")
    img = _build_synthetic_face()
    _, buffer = cv2.imencode(".jpg", img)
    image_bytes = buffer.tobytes()

    print("SkinAnalyzer motoru çalıştırılıyor...")
    analyzer = SkinAnalyzer()
    res = analyzer.analyze(image_bytes)

    print("\n--- ANALİZ BAŞARIYLA TAMAMLANDI ---")
    print(f"Genel Sağlık Puanı: {res['overall_health_score']} / 100")
    print(f"Durum Değerlendirmesi: {res['status_evaluation']}")
    print(f"Tespit Edilen Leke Sayısı: {res['blemish_analysis']['detected_spots_count']}")
    print(f"Leke Şiddet Puanı: {res['blemish_analysis']['blemish_severity_score']}")
    print(f"Kırışıklık Puanı: {res['texture_and_wrinkle_analysis']['wrinkle_score']}")
    print(f"Doku Pürüzsüzlük Skoru: {res['texture_and_wrinkle_analysis']['smoothness_score']}")
    print(f"GLCM Haralick Kontrast: {res['texture_and_wrinkle_analysis']['haralick_contrast']}")
    print(f"Bölge Bilgisi: {res['region_info']}")
    print(f"Bölgesel Özet: {res['regional_analysis']}")
    print(f"Görsel Çıktısı (Base64 uzunluğu): {len(res['annotated_image_base64'])} karakter.")


if __name__ == "__main__":
    run_test()
