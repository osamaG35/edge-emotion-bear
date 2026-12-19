// ============================================================
// SEVGI DOLU DUYGU + SARKI CIHAZI - ESP32-S3 (v9)
// ESP32, telefonun hotspot'una CLIENT olarak baglanir (Station modu)
// Bu sayede telefon kendi internet baglantisini korur
// Bilesenler: I2C LCD (16x2), 1x RGB LED, 2x Buton, Buzzer, DFPlayer Mini
// ============================================================

#include <WiFi.h>
#include <WebServer.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>
#include <HardwareSerial.h>

// ---- WIFI BILGILERI ----
// ESP32, telefonun hotspot'una client olarak baglanir.
// Ag adi ve sifre secrets.h icindedir (repoya girmez).
// Kurulum: secrets.h.example dosyasini secrets.h olarak kopyalayip doldurun.
#include "secrets.h"
const char* ssid = WIFI_SSID;
const char* password = WIFI_PASSWORD;

// ---- PIN TANIMLARI ----
#define RGB_KIRMIZI 4
#define RGB_YESIL   5
#define RGB_MAVI    6

#define BUTON_ONAY    15
#define BUTON_SIFIRLA 16

#define BUZZER       17

#define DFPLAYER_RX 18  // ESP32 RX <- DFPlayer TX
#define DFPLAYER_TX 19  // ESP32 TX -> DFPlayer RX

LiquidCrystal_I2C lcd(0x27, 16, 2);
WebServer server(80);
HardwareSerial dfSerial(1); // UART1 kullaniyoruz

// ---- DURUM DEGISKENLERI ----
String mevcutDuygu = "";
float mevcutGuven = 0.0;
bool onayBekleniyor = false;
bool onaylandi = false;
bool sifirlandi = false;
String sarkiAdi = "";
String sarkiSanatci = "";
bool sarkiHazir = false;

unsigned long sonButonZamani = 0;
const unsigned long BUTON_BEKLEME = 300;

// ---- LCD KAYAN YAZI ICIN DEGISKENLER ----
String kayanMetin1 = "";
String kayanMetin2 = "";
int kayanPozisyon1 = 0;
int kayanPozisyon2 = 0;
unsigned long sonKaymaZamani = 0;
const unsigned long KAYMA_HIZI = 400;

// ============================================================
// DFPLAYER MINI KOMUTLARI (manuel UART protokolu)
// Kutuphane kullanmadan, dogrudan komut gondererek calistiriyoruz
// - bu daha az bellek kullanir ve daha az bagimlilik gerektirir
// ============================================================

void dfKomutGonder(uint8_t komut, uint16_t parametre) {
  uint8_t paket[10];
  paket[0] = 0x7E; // start byte
  paket[1] = 0xFF; // versiyon
  paket[2] = 0x06; // komut uzunlugu
  paket[3] = komut;
  paket[4] = 0x00; // geri bildirim istemiyoruz
  paket[5] = (parametre >> 8) & 0xFF; // parametre yuksek byte
  paket[6] = parametre & 0xFF;        // parametre dusuk byte

  uint16_t checksum = 0;
  for (int i = 1; i <= 6; i++) checksum += paket[i];
  checksum = 0 - checksum;

  paket[7] = (checksum >> 8) & 0xFF;
  paket[8] = checksum & 0xFF;
  paket[9] = 0xEF; // end byte

  dfSerial.write(paket, 10);
}

void dfSesSeviyesi(int seviye) { // 0-30 arasi
  dfKomutGonder(0x06, seviye);
}

void dfCal(int dosyaNo) { // /mp3/0001.mp3 -> dosyaNo=1
  dfKomutGonder(0x03, dosyaNo);
}

void dfDurdur() {
  dfKomutGonder(0x16, 0);
}

// ============================================================
// SARKI -> DOSYA NUMARASI ESLEME
// Her duygu kategorisi icin ayrilmis dosya numara araligi.
// SD kartta /mp3/0001.mp3, /mp3/0002.mp3 ... seklinde olmali.
// ============================================================

int dosyaNoSec(String duygu) {
  int baslangic, bitis;

  if (duygu == "happy") { baslangic = 1; bitis = 2; }
  else if (duygu == "sad") { baslangic = 3; bitis = 4; }
  else if (duygu == "angry") { baslangic = 5; bitis = 6; }
  else if (duygu == "neutral") { baslangic = 7; bitis = 8; }
  else { return 1; }

  return baslangic + random(0, bitis - baslangic + 1);
}

// ============================================================
// LCD KAYAN YAZI FONKSIYONLARI
// ============================================================

void lcdAyarla(String satir1, String satir2) {
  kayanMetin1 = satir1;
  kayanMetin2 = satir2;
  kayanPozisyon1 = 0;
  kayanPozisyon2 = 0;
  lcdGuncelle(true);
}

String kayanParca(String metin, int pozisyon) {
  if (metin.length() <= 16) return metin;
  String genisletilmis = metin + "    ";
  int uzunluk = genisletilmis.length();
  pozisyon = pozisyon % uzunluk;
  String sonuc = "";
  for (int i = 0; i < 16; i++) {
    sonuc += genisletilmis[(pozisyon + i) % uzunluk];
  }
  return sonuc;
}

void lcdGuncelle(bool zorla) {
  if (!zorla && millis() - sonKaymaZamani < KAYMA_HIZI) return;
  sonKaymaZamani = millis();

  lcd.setCursor(0, 0);
  lcd.print(kayanParca(kayanMetin1, kayanPozisyon1));
  int yazilan1 = min((int)kayanMetin1.length(), 16);
  for (int i = yazilan1; i < 16; i++) lcd.print(" ");

  lcd.setCursor(0, 1);
  lcd.print(kayanParca(kayanMetin2, kayanPozisyon2));
  int yazilan2 = min((int)kayanMetin2.length(), 16);
  for (int i = yazilan2; i < 16; i++) lcd.print(" ");

  if (kayanMetin1.length() > 16) kayanPozisyon1++;
  if (kayanMetin2.length() > 16) kayanPozisyon2++;
}

// ============================================================
// YARDIMCI FONKSIYONLAR
// ============================================================

String duyguTurkce(String duygu) {
  if (duygu == "happy") return "Mutlu";
  if (duygu == "sad") return "Uzgun";
  if (duygu == "angry") return "Kizgin";
  if (duygu == "neutral") return "Sakin";
  return duygu;
}

void rgbRenkAyarla(String duygu) {
  if (duygu == "happy") {
    analogWrite(RGB_KIRMIZI, 255); analogWrite(RGB_YESIL, 200); analogWrite(RGB_MAVI, 0);
  } else if (duygu == "sad") {
    analogWrite(RGB_KIRMIZI, 0); analogWrite(RGB_YESIL, 50); analogWrite(RGB_MAVI, 255);
  } else if (duygu == "angry") {
    analogWrite(RGB_KIRMIZI, 255); analogWrite(RGB_YESIL, 0); analogWrite(RGB_MAVI, 0);
  } else if (duygu == "neutral") {
    analogWrite(RGB_KIRMIZI, 150); analogWrite(RGB_YESIL, 60); analogWrite(RGB_MAVI, 100);
  } else {
    rgbKapat();
  }
}

void rgbKapat() {
  analogWrite(RGB_KIRMIZI, 0);
  analogWrite(RGB_YESIL, 0);
  analogWrite(RGB_MAVI, 0);
}

void buzzerBip(int sure_ms) {
  digitalWrite(BUZZER, HIGH);
  delay(sure_ms);
  digitalWrite(BUZZER, LOW);
}

// ============================================================
// WEB API ENDPOINT'LERI
// ============================================================

void handleDuygu() {
  server.sendHeader("Access-Control-Allow-Origin", "*");

  if (server.method() != HTTP_POST) {
    server.send(405, "text/plain", "Method Not Allowed");
    return;
  }

  String body = server.arg("plain");
  Serial.println("Gelen veri: " + body);

  int emoIndex = body.indexOf("\"emotion\":\"") + 11;
  int emoEnd = body.indexOf("\"", emoIndex);
  mevcutDuygu = body.substring(emoIndex, emoEnd);

  int confIndex = body.indexOf("\"confidence\":") + 13;
  int confEnd = body.indexOf("}", confIndex);
  mevcutGuven = body.substring(confIndex, confEnd).toFloat();

  Serial.println("Duygu: " + mevcutDuygu + " | Guven: " + String(mevcutGuven));

  rgbRenkAyarla(mevcutDuygu);

  String guvenYuzde = String((int)(mevcutGuven * 100));
  lcdAyarla(duyguTurkce(mevcutDuygu) + " gorunuyorsun <3", "Onayla: %" + guvenYuzde);

  onayBekleniyor = true;
  onaylandi = false;
  sifirlandi = false;
  sarkiHazir = false;

  buzzerBip(100);

  server.send(200, "application/json", "{\"status\":\"ok\"}");
}

void handleDurum() {
  server.sendHeader("Access-Control-Allow-Origin", "*");

  String json = "{";
  json += "\"onaylandi\":" + String(onaylandi ? "true" : "false") + ",";
  json += "\"sifirlandi\":" + String(sifirlandi ? "true" : "false") + ",";
  json += "\"sarki_hazir\":" + String(sarkiHazir ? "true" : "false");
  json += "}";
  server.send(200, "application/json", json);

  if (sifirlandi) sifirlandi = false;
}

void handleSarki() {
  server.sendHeader("Access-Control-Allow-Origin", "*");

  if (server.method() != HTTP_POST) {
    server.send(405, "text/plain", "Method Not Allowed");
    return;
  }

  String body = server.arg("plain");

  int titleIndex = body.indexOf("\"title\":\"") + 9;
  int titleEnd = body.indexOf("\"", titleIndex);
  sarkiAdi = body.substring(titleIndex, titleEnd);

  int artistIndex = body.indexOf("\"artist\":\"") + 10;
  int artistEnd = body.indexOf("\"", artistIndex);
  sarkiSanatci = body.substring(artistIndex, artistEnd);

  Serial.println("Sarki: " + sarkiAdi + " - " + sarkiSanatci);

  lcdAyarla(sarkiAdi, sarkiSanatci);
  sarkiHazir = true;
  onayBekleniyor = false;

  // SARKIYI CAL - duygu kategorisine gore dosya numarasi secilir
  int dosyaNo = dosyaNoSec(mevcutDuygu);
  Serial.println("Calinan dosya: /mp3/" + String(dosyaNo) + ".mp3");
  dfCal(dosyaNo);

  buzzerBip(150);
  delay(100);
  buzzerBip(150);

  server.send(200, "application/json", "{\"status\":\"ok\"}");
}

void handleOptions() {
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.sendHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  server.sendHeader("Access-Control-Allow-Headers", "Content-Type");
  server.send(204);
}

// ============================================================
// SETUP
// ============================================================

void setup() {
  Serial.begin(115200);
  delay(1000);

  pinMode(RGB_KIRMIZI, OUTPUT);
  pinMode(RGB_YESIL, OUTPUT);
  pinMode(RGB_MAVI, OUTPUT);
  pinMode(BUZZER, OUTPUT);
  pinMode(BUTON_ONAY, INPUT_PULLUP);
  pinMode(BUTON_SIFIRLA, INPUT_PULLUP);
  rgbKapat();
  digitalWrite(BUZZER, LOW);

  // DFPlayer Mini baslat
  dfSerial.begin(9600, SERIAL_8N1, DFPLAYER_RX, DFPLAYER_TX);
  delay(1000);
  dfSesSeviyesi(20); // 0-30 arasi, 20 makul bir baslangic seviyesi
  Serial.println("DFPlayer Mini baslatildi.");

  Wire.begin(8, 3);
  lcd.init();
  lcd.backlight();
  lcdAyarla("Baslatiliyor...", "");

  WiFi.begin(ssid, password);
  Serial.println("Wi-Fi baglantisi baslatiliyor...");

  int deneme = 0;
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
    deneme++;
    if (deneme > 40) {
      Serial.println("\nBaglanti basarisiz! SSID/sifre kontrol et.");
      lcdAyarla("WiFi HATASI", "Kontrol et");
      return;
    }
  }

  IPAddress ip = WiFi.localIP();

  Serial.println("\nBAGLANTI BASARILI!");
  Serial.print("ESP32'nin IP adresi: "); Serial.println(ip);

  lcdAyarla("Hazir!", "IP: " + ip.toString());

  server.on("/api/duygu", HTTP_POST, handleDuygu);
  server.on("/api/duygu", HTTP_OPTIONS, handleOptions);
  server.on("/api/durum", HTTP_GET, handleDurum);
  server.on("/api/sarki", HTTP_POST, handleSarki);
  server.on("/api/sarki", HTTP_OPTIONS, handleOptions);

  server.begin();
  Serial.println("Web sunucusu baslatildi!");
}

// ============================================================
// LOOP
// ============================================================

void loop() {
  server.handleClient();
  lcdGuncelle(false);

  if (millis() - sonButonZamani > BUTON_BEKLEME) {

    if (onayBekleniyor && digitalRead(BUTON_ONAY) == LOW) {
      sonButonZamani = millis();
      onaylandi = true;
      onayBekleniyor = false;
      lcdAyarla("Onayladin <3", "Sarki seciliyor...");
      buzzerBip(80);
      Serial.println("Buton 1: ONAY basildi");
    }

    if (digitalRead(BUTON_SIFIRLA) == LOW) {
      sonButonZamani = millis();
      sifirlandi = true;
      onayBekleniyor = false;
      onaylandi = false;
      sarkiHazir = false;
      rgbKapat();
      dfDurdur(); // calan sarki varsa durdur
      lcdAyarla("Basa donduk", "Kameraya bak <3");
      buzzerBip(80);
      Serial.println("Buton 2: SIFIRLA basildi - sarki durduruldu");
    }
  }
}
