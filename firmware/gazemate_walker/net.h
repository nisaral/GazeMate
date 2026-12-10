// Wi-Fi without editing code. On power-up the robot joins the Wi-Fi saved on it (or the one in secrets.h, if that file
// exists). If it can't, it opens its own hotspot "GazeMate-XXXX" (password gazemate); join it from your phone, open
// http://192.168.4.1 and type your Wi-Fi name and password. They're saved on the robot and it restarts onto your Wi-Fi.
// The hotspot also stays usable as a direct link to the robot where there's no Wi-Fi at all.
// Also here: firmware updates over Wi-Fi (POST a .bin to /update), so the USB programmer is only needed once.
#pragma once
#include <WiFi.h>
#include <WebServer.h>
#include <DNSServer.h>
#include <Preferences.h>
#include <Update.h>
#include <ESPmDNS.h>
#if __has_include("secrets.h")
#include "secrets.h"
#define GM_HAVE_SECRETS 1
#endif

struct Net {
  DNSServer dns;
  bool apMode = false;
  String ssid, ip, apName;

  bool join(const String& s, const String& p, int tries = 40) {
    if (!s.length()) return false;
    WiFi.mode(WIFI_STA);
    WiFi.begin(s.c_str(), p.c_str());
    for (int i = 0; i < tries && WiFi.status() != WL_CONNECTED; i++) delay(250);
    return WiFi.status() == WL_CONNECTED;
  }
  void begin() {
    WiFi.setHostname("gazemate");
    Preferences pr; pr.begin("wifi", true);
    String s = pr.getString("ssid", ""), p = pr.getString("pass", "");
    pr.end();
    bool ok = join(s, p);
#ifdef GM_HAVE_SECRETS
    if (!ok) { s = WIFI_SSID; p = WIFI_PASS; ok = join(s, p); }
#endif
    if (ok) { ssid = s; ip = WiFi.localIP().toString(); MDNS.begin("gazemate"); MDNS.addService("http", "tcp", 80); return; }
    uint8_t mac[6]; WiFi.macAddress(mac);
    char name[20]; snprintf(name, sizeof name, "GazeMate-%02X%02X", mac[4], mac[5]);
    apName = name;
    WiFi.mode(WIFI_AP);
    WiFi.softAP(name, "gazemate");
    dns.start(53, "*", WiFi.softAPIP());                 // captive portal: any address opens the robot's page
    apMode = true; ip = WiFi.softAPIP().toString();
  }
  void loop() { if (apMode) dns.processNextRequest(); }

  void routes(WebServer& srv) {
    srv.on("/wifi", HTTP_GET, [&srv]() {
      int n = WiFi.scanNetworks();
      String opts;
      for (int i = 0; i < n && i < 20; i++) opts += "<option>" + WiFi.SSID(i) + "</option>";
      srv.send(200, "text/html", String(F("<!doctype html><meta name=viewport content='width=device-width,initial-scale=1'>"
        "<style>body{font:16px system-ui;margin:16px;background:#0f2236;color:#bfe3ff}input,button{font:16px system-ui;padding:10px;margin:6px 0;width:100%}</style>"
        "<h2>GazeMate Wi-Fi</h2><form method=post action=/wifi><label>Wi-Fi name<input name=s list=nets required></label>"
        "<datalist id=nets>")) + opts + F("</datalist><label>Password<input name=p type=password></label>"
        "<button>Save and restart</button></form><p>The robot restarts and joins this Wi-Fi. Find it at <b>http://gazemate.local</b> "
        "or at the address it prints on the serial monitor.</p>"));
    });
    srv.on("/wifi", HTTP_POST, [&srv]() {
      Preferences pr; pr.begin("wifi", false);
      pr.putString("ssid", srv.arg("s")); pr.putString("pass", srv.arg("p"));
      pr.end();
      srv.send(200, "text/html", "<meta name=viewport content='width=device-width'><p style='font:18px system-ui'>Saved. Restarting onto your Wi-Fi...</p>");
      delay(800); ESP.restart();
    });
    // firmware update over Wi-Fi: upload a .bin built by GitHub Actions or the Arduino IDE (Sketch > Export binary)
    srv.on("/update", HTTP_POST, [&srv]() {
      bool ok = !Update.hasError();
      srv.send(200, "text/plain", ok ? "Update done, restarting" : "Update failed");
      delay(500); if (ok) ESP.restart();
    }, [&srv]() {
      HTTPUpload& u = srv.upload();
      if (u.status == UPLOAD_FILE_START) Update.begin(UPDATE_SIZE_UNKNOWN);
      else if (u.status == UPLOAD_FILE_WRITE) Update.write(u.buf, u.currentSize);
      else if (u.status == UPLOAD_FILE_END) Update.end(true);
    });
  }
};
