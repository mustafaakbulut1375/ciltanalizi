# DermAI - Bilgisayara Kurulum Rehberi

## Gerekenler
| Program | Zorunlu mu? | Not |
|---|---|---|
| **Python 3.10 - 3.12** | Evet | Kurarken **"Add Python to PATH"** kutusunu işaretleyin |
| **JDK 17 veya 21** | Hayır (veritabanı/geçmiş için) | JDK 23 ve üstü Lombok ile sorun çıkarır, kullanmayın |
| **Apache Maven 3.9+** | Hayır (JDK ile birlikte) | `mvn -v` komutu çalışmalı |

Java/Maven yoksa sistem yine çalışır: analiz motoru ve arayüz Python servisinden (port 8000) sunulur. Sadece analiz geçmişi (H2 veritabanı) olmaz.

## Adımlar
1. Klasörü bir yere çıkarın (yolda Türkçe karakter/boşluk olmaması en sağlıklısıdır, örn. `C:\DermAI`).
2. **`1_KURULUM.bat`** dosyasına çift tıklayın. Sanal ortam (`.venv`) kurulur, kütüphaneler yüklenir ve hızlı test çalışır. "Motor sorunsuz çalışıyor!" yazısını görmelisiniz.
3. **`SISTEMI_BASLAT.bat`** dosyasına çift tıklayın.
   - Maven varsa: Python (8000) + Spring Boot (8080) açılır, tarayıcıda `http://localhost:8080` açılır.
   - Maven yoksa: yalnızca Python açılır, tarayıcıda `http://localhost:8000` açılır.
4. Sayfanın üst köşesinde yeşil "Bağlı" yazısını görün, fotoğraf yükleyip **Analizi Başlat**'a basın.
5. Veritabanı kayıtları: `http://localhost:8080/h2-console` (JDBC URL: `jdbc:h2:mem:dermaidb`, kullanıcı `sa`, şifre boş). Kayıtlar bellekte tutulur, sunucu kapanınca silinir.

## Elle çalıştırma (bat kullanmadan)
```
cd ai_service
..\.venv\Scripts\python.exe -m uvicorn main:app --port 8000
```
Başka bir terminalde:
```
cd backend
mvn spring-boot:run
```

## Sakal / çene davranışı
Çene bölgesi artık analize dahil edilir. Sakal yoğunluğu, alın ve yanaklardan alınan ten parlaklığına göre ölçülür:

| `beard_ratio` | Davranış |
|---|---|
| 0.08'in altı | Sakalsız kabul edilir, çene olduğu gibi analize girer |
| 0.08 - 0.45 | Seyrek sakal: kıllı pikseller çıkarılır, çene analize girer |
| 0.45 ve üstü | Yoğun sakal: çene analiz dışı bırakılır, arayüzde sebep yazılır |

Eşikler `ai_service/analyzer.py` dosyasının başındaki `BEARD_HEAVY_RATIO` ve `BEARD_LIGHT_RATIO` sabitleridir. Kendi fotoğraflarınızla deneyip ayarlayın:
- `SISTEMI_BASLAT.bat` içinde `DERMAI_DEBUG=1` olduğundan Python penceresinde her analizde `beard_ratio` yazılır ve `ai_service` klasörüne `debug_mask.png` (analiz edilen bölge) kaydedilir.
- Yoğun sakallı birinde çene görünmüyorsa oran 0.45'in üstündedir; bilerek dışlanmıştır. Çeneyi yine de dahil etmek isterseniz `BEARD_HEAVY_RATIO` değerini yükseltin.

## Sık karşılaşılan sorunlar
- **"YuNet aktif mi: False"**: `ai_service/yunet.onnx` dosyası yok ya da adı farklı. Dosya adı tam olarak `yunet.onnx` olmalı (bu pakette hazır).
- **Sayfada "Sunucu Bekleniyor"**: Python penceresi kapanmış ya da hata vermiş olabilir, pencereyi kontrol edin.
- **8080 açılmıyor**: Maven'in ilk indirmesi uzun sürebilir; Spring penceresinde "Started SkinAnalysisApplication" yazısını bekleyin. Port doluysa `application.properties` içinde `server.port` değiştirin (ve `frontend/app.js` içindeki 8080'leri güncelleyin).
- **`pip install` hata veriyor**: Python sürümünüz 3.13+ ise 3.12 kurun.
- Frontend dosyaları tek yerde durur: `frontend/`. Spring Boot derlenirken bu klasörü otomatik pakete katar; kopyalamanız gerekmez.
