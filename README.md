# CV Kariyer Koçu

Google'ın Gemini AI teknolojisi kullanarak CV analizi yapan ve kişiselleştirilmiş kariyer rehberliği sunan modern platform.

## Özellikler

### 🔍 ATS Uyumluluk Kontrolü
- CV'lerin İnsan Kaynakları sistemleriyle uyumluluğunu analiz eder
- 0-100 arası uyumluluk puanı verir
- Eksik anahtar kelimeleri ve format sorunlarını tespit eder
- Uygulanabilir iyileştirme önerileri sunar

### 🎯 Kariyer Planlama
- Kişiselleştirilmiş kariyer gelişim planları oluşturur
- Deneyim seviyesine göre özel öneriler
- Kısa, orta ve uzun vadeli hedef belirleme
- Beceri geliştirme ve sertifikasyon önerileri

### 🗺️ Öğrenim Yol Haritası
- Özelleştirilmiş öğrenim rotaları oluşturur
- Öğrenci ve profesyonel profilleri otomatik algılar
- Aşamalı öğrenim planı ve net kilometre taşları
- Beceri geliştirme için kaynak önerileri

### 💬 AI Sohbet Asistanı
- Yapay zeka kariyer koçu ile gerçek zamanlı sohbet
- Yüklenen CV'ye göre bağlama duyarlı yanıtlar
- Kariyer geliştirme konularında uzman bilgi
- Kariyer sorularına anlık cevaplar

### ⚡ Gerçek Zamanlı Özellikler
- WebSocket tabanlı canlı güncellemeler
- Analiz süreçleri için ilerleme takibi
- Yazma göstergeleri ile anlık sohbet yanıtları
- Canlı bağlantı durumu izleme

## Teknoloji Yığını

### Backend
- **FastAPI** - Modern Python web framework
- **Google Gemini AI** - Analiz için gelişmiş dil modeli
- **WebSocket** - Gerçek zamanlı çift yönlü iletişim
- **PyPDF2** - PDF metin çıkarma
- **python-docx** - Word belge işleme

### Frontend
- **Vanilla JavaScript** - Framework bağımlılığı yok
- **Modern CSS** - CSS değişkenleri ile responsive tasarım
- **WebSocket API** - Gerçek zamanlı arayüz güncellemeleri
- **Koyu/Açık Mod** - Kullanıcı tercih desteği

## Kurulum

### Ön Gereksinimler
- Python 3.8+
- Google AI API Anahtarı ([Buradan alın](https://ai.google.dev/))

### Kurulum Adımları

1. **Projeyi klonlayın**
   ```bash
   git clone <repository-url>
   cd cv-career-coach
   ```

2. **Gerekli paketleri yükleyin**
   ```bash
   pip install fastapi uvicorn python-dotenv langchain-google-genai PyPDF2 python-docx
   ```

3. **Ortam dosyası oluşturun**
   ```bash
   # Proje kökünde .env dosyası oluşturun
   GOOGLE_API_KEY=buraya_google_ai_api_anahtarinizi_yazin
   
   # Opsiyonel konfigürasyonlar
   HOST=127.0.0.1
   PORT=8000
   GEMINI_MODEL=gemini-1.5-flash
   GEMINI_TEMPERATURE=0.7
   GEMINI_MAX_TOKENS=2048
   ```

4. **Sunucuyu başlatın**
   ```bash
   python main.py
   ```

5. **Tarayıcınızda açın**
   `http://127.0.0.1:8000` adresine gidin

## API Endpoints

### Dosya Yönetimi
- `POST /upload-cv` - CV dosyası yükle (PDF, DOCX, TXT destekli)

### Analiz Servisleri
- `POST /analyze-cv` - ATS uyumluluk analizi
- `POST /career-planning` - Kariyer planı oluştur
- `POST /create-roadmap` - Öğrenim yol haritası oluştur
- `POST /chat` - AI ile sohbet et

### Sistem
- `GET /health` - Sistem durumu kontrolü
- `POST /feedback` - Geri bildirim gönder

### WebSocket
- `WS /ws/{client_id}` - Gerçek zamanlı iletişim

## Kullanım

### 1. CV Yükleme
- Ana sayfada "Choose File" butonuna tıklayın
- PDF, Word (.docx) veya metin (.txt) formatında CV'nizi seçin
- Dosya otomatik olarak işlenecek ve metin çıkarılacaktır

### 2. ATS Kontrolü
- Sol menüden "ATS Checker" sekmesine gidin
- Deneyim seviyenizi seçin
- İsteğe bağlı olarak hedef pozisyon ve iş tanımı ekleyin
- "Analyze CV" butonuna tıklayın
- Gerçek zamanlı ilerleme güncellemeleri görün

### 3. Kariyer Planı
- "Career Planning" sekmesine gidin
- Zaman dilimini seçin (3 ay - 5 yıl)
- Hedef rolünüzü girin
- "Create Career Plan" ile planınızı oluşturun

### 4. Öğrenim Yol Haritası
- "Create Road Map" sekmesine gidin
- Öğrenim süresini belirleyin
- Hedef rolünüzü girin
- "Generate Roadmap" ile yol haritanızı oluşturun

### 5. AI Sohbet
- Ana sayfadaki sohbet alanını kullanın
- CV'nizle ilgili sorular sorun
- Kariyer tavsiyeleri alın
- Gerçek zamanlı yanıtlar alın

## Konfigürasyon

Sistem tamamen ortam değişkenleri ile yapılandırılabilir. `.env` dosyanızda şu değişkenleri kullanabilirsiniz:

### Temel Konfigürasyon
```bash
# Zorunlu
GOOGLE_API_KEY=your_api_key_here

# Sunucu ayarları
HOST=127.0.0.1
PORT=8000
RELOAD=false

# AI Model ayarları
GEMINI_MODEL=gemini-1.5-flash
GEMINI_TEMPERATURE=0.7
GEMINI_MAX_TOKENS=2048

# Uygulama bilgileri
APP_TITLE=CV Kariyer Koçu
APP_VERSION=1.0.0
APP_DESCRIPTION=CV Analizi ve Kariyer Planlama Sistemi
```

### Gelişmiş Konfigürasyon
```bash
# Desteklenen dosya formatları
SUPPORTED_FILE_EXTENSIONS=.pdf,.txt,.docx

# Metin kodlaması
TEXT_FILE_ENCODING=utf-8

# Hata ayıklama
SHOW_FULL_TRACEBACK=true

# Template ayarları
TEMPLATE_DIR=templates
TEMPLATE_FILE=index.html
```

## Dosya Yapısı

```
cv-career-coach/
├── main.py              # Ana backend sunucu
├── index.html           # Frontend arayüz
├── .env                 # Ortam değişkenleri
├── requirements.txt     # Python bağımlılıkları (opsiyonel)
└── README.md           # Bu dosya
```

## Özellikler ve Yetenekler

### AI Analiz Yetenekleri
- **Metin Tabanlı Analiz**: Vektör veritabanı gerektirmez
- **Dinamik Prompt Oluşturma**: Her analiz tipi için özel prompt'lar
- **Çoklu Format Desteği**: PDF, Word, metin dosyaları
- **Bağlama Duyarlı**: CV içeriğine göre özel yanıtlar

### Kullanıcı Deneyimi
- **Responsive Tasarım**: Mobil ve masaüstü uyumlu
- **Karanlık Mod**: Göz yormayan tema
- **Gerçek Zamanlı**: Anlık güncellemeler
- **İlerleme Takibi**: Analiz süreçlerini görsel takip

### Sistem Mimarisi
- **Hafızada Depolama**: Basit ve hızlı
- **WebSocket Desteği**: Gerçek zamanlı iletişim
- **RESTful API**: Standart HTTP endpoints
- **Modüler Yapı**: Kolay genişletilebilir

## Güvenlik ve Gizlilik

- CV verileri yalnızca analiz süresi boyunca bellekte tutulur
- Dosyalar sunucuda kalıcı olarak saklanmaz
- API anahtarları ortam değişkenlerinde güvenli saklanır
- CORS desteği ile güvenli cross-origin istekler


### Log İzleme
Konsol çıktısında detaylı işlem logları görüntülenir:
- Dosya yükleme durumu
- AI analiz aşamaları  
- WebSocket bağlantı durumu
- Hata detayları



---

**Geliştirici Notu**: Bu sistem tamamen metin tabanlı analiz kullanır ve herhangi bir vektör veritabanı veya gömme (embedding) gerektirmez. Bu sayede kurulum ve kullanım oldukça basittir.
