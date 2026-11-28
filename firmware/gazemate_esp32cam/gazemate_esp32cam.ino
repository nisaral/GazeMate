// GazeMate ESP32-CAM firmware (AI-Thinker board)
// - Port 80: phone UI "/", "/servo?pan=&tilt=&laser=0|1", "/state", "/capture"
// - Port 81: MJPEG "/stream"
// Libraries: esp32 core (Espressif) 3.x, ESP32Servo
#include <WiFi.h>
#include "esp_camera.h"
#include "esp_http_server.h"
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"
#include <ESP32Servo.h>
#include "secrets.h"   // defines WIFI_SSID, WIFI_PASS (copy secrets.example.h)

// ---- Servo config ----
#define PAN_PIN  14
#define TILT_PIN 15
#define PAN_MIN 0
#define PAN_MAX 180
#define TILT_MIN 30     // limit tilt so the camera doesn't hit the bracket
#define TILT_MAX 150

// v1.1 pointer: 1 mW (class 2) laser dot module switched by an NPN transistor on GPIO13.
// Safety: the laser auto-shuts off LASER_TIMEOUT_MS after the last command, and is refused when the
// head looks above the desk. Set LASER_TILT_LIMIT after assembly so "allowed" means "at or below desk level".
#define LASER_PIN 13
#define LASER_TIMEOUT_MS 2000
#define LASER_TILT_LIMIT 90      // laser allowed only while tilt <= this (flip the test if your tilt is mirrored)

// ---- AI-Thinker camera pins ----
#define PWDN_GPIO_NUM 32
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM 0
#define SIOD_GPIO_NUM 26
#define SIOC_GPIO_NUM 27
#define Y9_GPIO_NUM 35
#define Y8_GPIO_NUM 34
#define Y7_GPIO_NUM 39
#define Y6_GPIO_NUM 36
#define Y5_GPIO_NUM 21
#define Y4_GPIO_NUM 19
#define Y3_GPIO_NUM 18
#define Y2_GPIO_NUM 5
#define VSYNC_GPIO_NUM 25
#define HREF_GPIO_NUM 23
#define PCLK_GPIO_NUM 22

Servo panServo, tiltServo;
volatile int panDeg = 90, tiltDeg = 90;
volatile bool laserOn = false;
volatile unsigned long laserCmdMs = 0;

static void set_laser(bool on) {
  laserOn = on && tiltDeg <= LASER_TILT_LIMIT;
  digitalWrite(LASER_PIN, laserOn ? HIGH : LOW);
}
httpd_handle_t ctrl_httpd = NULL, stream_httpd = NULL;

static const char INDEX_HTML[] PROGMEM = R"HTML(
<!doctype html><html><head><meta name=viewport content="width=device-width,initial-scale=1">
<title>GazeMate</title><style>body{font-family:sans-serif;text-align:center;background:#111;color:#eee}
img{width:100%;max-width:640px}input{width:90%}</style></head><body>
<h2>GazeMate</h2><img id=v><p>Pan <input type=range id=p min=0 max=180 value=90></p>
<p>Tilt <input type=range id=t min=30 max=150 value=90></p>
<script>
document.getElementById('v').src=location.protocol+'//'+location.hostname+':81/stream';
let busy=false;function send(){if(busy)return;busy=true;
fetch('/servo?pan='+p.value+'&tilt='+t.value).finally(()=>busy=false);}
p.oninput=send;t.oninput=send;
</script></body></html>)HTML";

static int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

static esp_err_t send_state(httpd_req_t *req) {
  char buf[80];
  snprintf(buf, sizeof(buf), "{\"pan\":%d,\"tilt\":%d,\"laser\":%d,\"ms\":%lu}",
           panDeg, tiltDeg, laserOn ? 1 : 0, millis());
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_sendstr(req, buf);
}

static esp_err_t index_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_sendstr(req, INDEX_HTML);
}

static esp_err_t servo_handler(httpd_req_t *req) {
  char q[64], v[8];
  if (httpd_req_get_url_query_str(req, q, sizeof(q)) == ESP_OK) {
    if (httpd_query_key_value(q, "pan", v, sizeof(v)) == ESP_OK)
      panDeg = clampi(atoi(v), PAN_MIN, PAN_MAX);
    if (httpd_query_key_value(q, "tilt", v, sizeof(v)) == ESP_OK)
      tiltDeg = clampi(atoi(v), TILT_MIN, TILT_MAX);
    panServo.write(panDeg);
    tiltServo.write(tiltDeg);
    if (httpd_query_key_value(q, "laser", v, sizeof(v)) == ESP_OK) {
      laserCmdMs = millis();
      set_laser(atoi(v) == 1);
    } else if (laserOn) {
      set_laser(true);   // re-check the tilt interlock after every move
    }
  }
  return send_state(req);
}

static esp_err_t state_handler(httpd_req_t *req) { return send_state(req); }

static esp_err_t capture_handler(httpd_req_t *req) {
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) { httpd_resp_send_500(req); return ESP_FAIL; }
  httpd_resp_set_type(req, "image/jpeg");
  esp_err_t r = httpd_resp_send(req, (const char *)fb->buf, fb->len);
  esp_camera_fb_return(fb);
  return r;
}

#define BOUNDARY "gazemateframe"
static esp_err_t stream_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "multipart/x-mixed-replace;boundary=" BOUNDARY);
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  char part[96];
  while (true) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) return ESP_FAIL;
    size_t hl = snprintf(part, sizeof(part),
      "\r\n--" BOUNDARY "\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n", fb->len);
    esp_err_t r = httpd_resp_send_chunk(req, part, hl);
    if (r == ESP_OK) r = httpd_resp_send_chunk(req, (const char *)fb->buf, fb->len);
    esp_camera_fb_return(fb);
    if (r != ESP_OK) return r;   // client disconnected
  }
}

static bool init_camera() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0; c.ledc_timer = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM; c.pin_d1 = Y3_GPIO_NUM; c.pin_d2 = Y4_GPIO_NUM; c.pin_d3 = Y5_GPIO_NUM;
  c.pin_d4 = Y6_GPIO_NUM; c.pin_d5 = Y7_GPIO_NUM; c.pin_d6 = Y8_GPIO_NUM; c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk = XCLK_GPIO_NUM; c.pin_pclk = PCLK_GPIO_NUM; c.pin_vsync = VSYNC_GPIO_NUM;
  c.pin_href = HREF_GPIO_NUM; c.pin_sccb_sda = SIOD_GPIO_NUM; c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_pwdn = PWDN_GPIO_NUM; c.pin_reset = RESET_GPIO_NUM;
  c.xclk_freq_hz = 20000000; c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAMESIZE_QVGA;   // 320x240: good fps/latency trade-off
  c.jpeg_quality = 12; c.fb_count = psramFound() ? 2 : 1;
  c.grab_mode = CAMERA_GRAB_LATEST; // always newest frame -> lower latency
  c.fb_location = psramFound() ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  return esp_camera_init(&c) == ESP_OK;
}

static void start_servers() {
  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  httpd_uri_t idx = {"/", HTTP_GET, index_handler, NULL};
  httpd_uri_t srv = {"/servo", HTTP_GET, servo_handler, NULL};
  httpd_uri_t st  = {"/state", HTTP_GET, state_handler, NULL};
  httpd_uri_t cap = {"/capture", HTTP_GET, capture_handler, NULL};
  if (httpd_start(&ctrl_httpd, &cfg) == ESP_OK) {
    httpd_register_uri_handler(ctrl_httpd, &idx);
    httpd_register_uri_handler(ctrl_httpd, &srv);
    httpd_register_uri_handler(ctrl_httpd, &st);
    httpd_register_uri_handler(ctrl_httpd, &cap);
  }
  cfg.server_port = 81; cfg.ctrl_port += 1;
  httpd_uri_t stm = {"/stream", HTTP_GET, stream_handler, NULL};
  if (httpd_start(&stream_httpd, &cfg) == ESP_OK)
    httpd_register_uri_handler(stream_httpd, &stm);
}

void setup() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0); // tolerate small dips; real fix = separate servo supply
  Serial.begin(115200);
  pinMode(LASER_PIN, OUTPUT); digitalWrite(LASER_PIN, LOW);   // laser off from the first instant

  if (!init_camera()) { Serial.println("Camera init failed"); delay(3000); ESP.restart(); }

  // Camera uses LEDC timer 0; give servos other timers.
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  panServo.setPeriodHertz(50);  tiltServo.setPeriodHertz(50);
  panServo.attach(PAN_PIN, 500, 2400);
  tiltServo.attach(TILT_PIN, 500, 2400);
  panServo.write(panDeg); tiltServo.write(tiltDeg);

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);         // lower latency
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("WiFi");
  while (WiFi.status() != WL_CONNECTED) { delay(400); Serial.print("."); }
  Serial.printf("\nGazeMate ready: http://%s/  stream: http://%s:81/stream\n",
                WiFi.localIP().toString().c_str(), WiFi.localIP().toString().c_str());
  start_servers();
}

void loop() {
  // dead-man switch: no laser command for LASER_TIMEOUT_MS -> off
  if (laserOn && millis() - laserCmdMs > LASER_TIMEOUT_MS) set_laser(false);
  delay(50);
}
