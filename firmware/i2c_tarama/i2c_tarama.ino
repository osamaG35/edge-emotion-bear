#include <Wire.h>

void setup() {
  Wire.begin(8  , 3); // SDA=GPIO8, SCL=GPIO3
  Serial.begin(115200);
  delay(1000);
  Serial.println("\nI2C tarama basliyor...");
}

void loop() {
  int bulunanCihaz = 0;

  for (byte adres = 1; adres < 127; adres++) {
    Wire.beginTransmission(adres);
    byte hata = Wire.endTransmission();

    if (hata == 0) {
      Serial.print("I2C cihaz bulundu, adres: 0x");
      if (adres < 16) Serial.print("0");
      Serial.println(adres, HEX);
      bulunanCihaz++;
    }
  }

  if (bulunanCihaz == 0) {
    Serial.println("Hicbir I2C cihazi bulunamadi! Baglantilari kontrol et.");
  } else {
    Serial.println("Tarama tamamlandi.");
  }

  delay(3000);
}
