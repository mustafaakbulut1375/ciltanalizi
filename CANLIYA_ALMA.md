# DermAI — Ücretsiz Canlıya Alma Rehberi (Render + Neon PostgreSQL)

Bu rehberle projeyi **hiç ücret ödemeden (\$0)** gerçek bir `https://...` adresinde yayına alabilirsin.

---

## 1. Adım: Ücretsiz PostgreSQL Veritabanı (Neon)
1. [neon.tech](https://neon.tech) adresine GitHub hesabınla giriş yap ve **Create Project** de (`dermaidb`).
2. Dashboard'da **Connection Details** bölümünden şu 3 bilgiyi not et:
   - **Host:** örn. `ep-xxx-pooler.eu-central-1.aws.neon.tech`
   - **Database:** `neondb`
   - **Username & Password**
3. Spring Boot JDBC URL formatın şöyle olacak:
   ```
   jdbc:postgresql://<HOST>/<DATABASE>?sslmode=require
   ```

---

## 2. Adım: Ücretsiz Gemini API Anahtarı (İsteğe Bağlı)
1. [aistudio.google.com/apikey](https://aistudio.google.com/apikey) adresinden ücretsiz `GEMINI_API_KEY` oluştur.
2. Anahtarı girmezsen sistem otomatik olarak yerleşik hibrit ön rapor motorunu kullanır (hata vermez).

---

## 3. Adım: Render'da Tek Tıkla Yayınlama
1. [render.com](https://render.com) adresine GitHub hesabınla giriş yap.
2. Üstten **New + → Blueprint** seçeneğine tıkla.
3. `mustafaakbulut1375/ciltanalizi` reponu seç ve **Connect** de.
4. Render, repodaki `render.yaml` dosyasını otomatik okuyup 2 servis oluşturacak:
   - `dermai-ai` (Python FastAPI)
   - `dermai-backend` (Java Spring Boot + Web Arayüzü)
5. `dermai-backend` için senden istediği ortam değişkenlerini gir:
   - `SPRING_DATASOURCE_URL` → `jdbc:postgresql://<HOST>/<DATABASE>?sslmode=require`
   - `SPRING_DATASOURCE_USERNAME` → Neon kullanıcı adın
   - `SPRING_DATASOURCE_PASSWORD` → Neon şifren
   - `GEMINI_API_KEY` → Google AI Studio anahtarın (opsiyonel)
   - `MAIL_USERNAME` → Gmail adresin (opsiyonel — doğrulama kodu maili için)
   - `MAIL_PASSWORD` → Google Hesabı → Güvenlik → Uygulama Şifreleri'nden 16 haneli şifre (opsiyonel)
6. **Apply** butonuna bas. 3–5 dakika içinde iki servis de derlenip yayına alınacaktır.

> **Not:** `AI_SERVICE_URL` değeri `dermai-ai` servisinin URL'sine otomatik bağlanır. Eğer Render bunu `https://` olmadan `host:port` olarak verirse, `dermai-backend` → **Environment** sekmesinden `AI_SERVICE_URL` değerini doğrudan `https://dermai-ai.onrender.com` olarak güncelleyebilirsin.

---

## Alternatif: Kendi Sunucunda / Bilgisayarında Docker Compose
```bash
docker compose up --build -d
```
Ardından tarayıcıda `http://localhost:8080` adresini açabilirsin.
