/*
 * ============================================================================
 * Project: Electromyography Based Prosthetic Limb Control using AI
 * Module : Brownout-Safe Prosthetic Hand Controller (MyoWare sEMG + 2x SG90)
 * Target : Arduino Uno R3 (ATmega328P)
 * ============================================================================
 * Wiring:
 *   - MyoWare EMG Sensor: (+) -> 5V (Row 5), (-) -> GND (Row 10), SIG -> A0
 *   - Servo 1 (Pinky/Ring): Red -> 5V, Brown -> GND, Orange -> Pin 9
 *   - Servo 2 (Thumb/Idx/Mid): Red -> 5V, Brown -> GND, Orange -> Pin 10
 * ============================================================================
 */

#include <Servo.h>

const int PIN_EMG = A0;
const int PIN_SERVO_1 = 9;
const int PIN_SERVO_2 = 10;
const int LED_PIN = 13;

Servo servo1;
Servo servo2;

// Persist user's verified calibrated limits as safe defaults
int openAngle1 = 30,  closeAngle1 = 140;
int openAngle2 = 159, closeAngle2 = 30;

float currentAngle1 = 30.0;
float currentAngle2 = 159.0;
float targetAngle1  = 30.0;
float targetAngle2  = 159.0;
int lastWritten1 = -1;
int lastWritten2 = -1;

const unsigned long SAMPLE_INTERVAL_MS = 10;  // 100 Hz EMG streaming
const unsigned long SERVO_STEP_MS = 12;       // Alternating servo tick
const float MAX_STEP_DEG = 2.5;               // Smooth motion, low current spike

unsigned long prevSampleMs = 0;
unsigned long prevServoMs = 0;
bool servoTurn = false;
String cmdBuffer = "";

int clampAngle(int a) {
  if (a < 10) return 10;
  if (a > 175) return 175;
  return a;
}

float stepToward(float cur, float tgt, float maxStep) {
  float diff = tgt - cur;
  if (abs(diff) <= maxStep) return tgt;
  return cur + (diff > 0 ? maxStep : -maxStep);
}

void writeIfChanged(Servo &sv, float angleF, int &lastW) {
  int a = (int)round(angleF);
  if (a != lastW) {
    sv.write(a);
    lastW = a;
  }
}

void processCommand(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;

  if (cmd.startsWith("G:")) {
    int pct = constrain(cmd.substring(2).toInt(), 0, 100);
    float t = pct / 100.0;
    targetAngle1 = openAngle1 + t * (closeAngle1 - openAngle1);
    targetAngle2 = openAngle2 + t * (closeAngle2 - openAngle2);
  }
  else if (cmd.startsWith("RAW:")) {
    int comma = cmd.indexOf(',', 4);
    if (comma > 4) {
      targetAngle1 = clampAngle(cmd.substring(4, comma).toInt());
      targetAngle2 = clampAngle(cmd.substring(comma + 1).toInt());
    }
  }
  else if (cmd.startsWith("CAL:")) {
    int p1 = cmd.indexOf(',', 4);
    int p2 = cmd.indexOf(',', p1 + 1);
    int p3 = cmd.indexOf(',', p2 + 1);
    if (p1 > 4 && p2 > p1 && p3 > p2) {
      openAngle1  = clampAngle(cmd.substring(4, p1).toInt());
      closeAngle1 = clampAngle(cmd.substring(p1 + 1, p2).toInt());
      openAngle2  = clampAngle(cmd.substring(p2 + 1, p3).toInt());
      closeAngle2 = clampAngle(cmd.substring(p3 + 1).toInt());
    }
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_EMG, INPUT);
  pinMode(LED_PIN, OUTPUT);

  // Stagger servo attach to avoid startup USB over-current spike
  servo1.attach(PIN_SERVO_1);
  writeIfChanged(servo1, openAngle1, lastWritten1);
  delay(250);

  servo2.attach(PIN_SERVO_2);
  writeIfChanged(servo2, openAngle2, lastWritten2);
  delay(150);

  currentAngle1 = openAngle1;
  currentAngle2 = openAngle2;
  targetAngle1 = openAngle1;
  targetAngle2 = openAngle2;

  Serial.println("BOOT:READY");
}

void loop() {
  unsigned long now = millis();

  // 1. Read incoming Python commands without blocking
  while (Serial.available() > 0) {
    char ch = (char)Serial.read();
    if (ch == '\n' || ch == '\r') {
      if (cmdBuffer.length() > 0) {
        processCommand(cmdBuffer);
        cmdBuffer = "";
      }
    } else if (cmdBuffer.length() < 48) {
      cmdBuffer += ch;
    }
  }

  // 2. Alternate servo updates so peak currents do not overlap
  if (now - prevServoMs >= SERVO_STEP_MS) {
    prevServoMs = now;
    servoTurn = !servoTurn;
    if (servoTurn) {
      currentAngle1 = stepToward(currentAngle1, targetAngle1, MAX_STEP_DEG);
      writeIfChanged(servo1, currentAngle1, lastWritten1);
    } else {
      currentAngle2 = stepToward(currentAngle2, targetAngle2, MAX_STEP_DEG);
      writeIfChanged(servo2, currentAngle2, lastWritten2);
    }
  }

  // 3. Stream EMG at 100 Hz
  if (now - prevSampleMs >= SAMPLE_INTERVAL_MS) {
    prevSampleMs = now;
    int rawEMG = analogRead(PIN_EMG);
    Serial.print("EMG:");
    Serial.println(rawEMG);
  }
}
