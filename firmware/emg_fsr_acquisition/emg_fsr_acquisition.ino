/*
 * ============================================================================
 * Project: Electromyography Based Prosthetic Limb Control using AI
 * Module : Dual-Channel Telemetry Firmware (sEMG + FSR) - 1 kOhm Divider Mode
 * Target : Arduino Uno R3 (ATmega328P)
 * ============================================================================
 * Wiring (with Breadboard 1 kOhm Pull-Down Divider for smooth FSR range):
 *   - MyoWare EMG Sensor:
 *       (+) / VIN  --> Arduino 5V (via breadboard Row 5)
 *       (-) / GND  --> Arduino GND (1st GND pin on Power header)
 *       SIG / ENV  --> Arduino Analog Pin A0 (Envelope sEMG)
 *
 *   - Force Sensitive Resistor (FSR):
 *       FSR Wire 1 --> Arduino 5V (via breadboard Row 5)
 *       FSR Wire 2 --> Arduino A1 AND 1 kOhm resistor to GND (Row 10 -> Row 15)
 * ============================================================================
 * Telemetry Format (100 Hz / 10ms):
 *   Timestamp_ms,ADC_Raw_sEMG,ADC_Raw_FSR
 *   e.g.: 15420,385,420
 * ============================================================================
 */

const int PIN_EMG = A0;      // Analog input for MyoWare envelope
const int PIN_FSR = A1;      // Analog input for FSR with external 1 kOhm pull-down
const int LED_PIN = 13;      // Onboard status indicator LED

const unsigned long SAMPLE_INTERVAL_MS = 10; // 100 Hz sampling rate (10ms)
unsigned long previousMillis = 0;

void setup() {
  // Initialize USB UART Serial at 115200 baud for rapid, low-latency streaming
  Serial.begin(115200);
  
  pinMode(PIN_EMG, INPUT);
  
  // External 1 kOhm pull-down resistor on breadboard provides smooth 0-1023 FSR range
  pinMode(PIN_FSR, INPUT);
  
  pinMode(LED_PIN, OUTPUT);

  // Blink LED 3 times to indicate successful initialization
  for (int i = 0; i < 3; i++) {
    digitalWrite(LED_PIN, HIGH);
    delay(100);
    digitalWrite(LED_PIN, LOW);
    delay(100);
  }
}

void loop() {
  unsigned long currentMillis = millis();

  // Precise 100 Hz timing loop
  if (currentMillis - previousMillis >= SAMPLE_INTERVAL_MS) {
    previousMillis = currentMillis;

    // 1. Read EMG envelope from MyoWare (0 - 1023)
    int rawEMG = analogRead(PIN_EMG);

    // 2. Read FSR voltage divider (0 = untouched, rises smoothly with squeeze force)
    int rawFSR = analogRead(PIN_FSR);
    if (rawFSR < 10) {
      rawFSR = 0; // Filter tiny baseline resting noise floor
    }

    // 3. Transmit telemetry with labels for Arduino IDE 2.x Plotter & Python parser
    Serial.print("EMG:");
    Serial.print(rawEMG);
    Serial.print(" FSR:");
    Serial.println(rawFSR);

    // Visual heartbeat indicator (toggles every 500ms)
    if ((currentMillis / 500) % 2 == 0) {
      digitalWrite(LED_PIN, HIGH);
    } else {
      digitalWrite(LED_PIN, LOW);
    }
  }
}
