package com.basil.almukh;

import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.view.WindowInsets;
import android.webkit.RenderProcessGoneDetail;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.Map;
import java.util.regex.Pattern;

/** يعرض صفحة التطبيق من ملفاته. المخ كله بايثون داخل الصفحة، وهنا بابان فقط: الملفات، وشبكة زبير حين يبحث. */
public class MainActivity extends Activity {
    private static final String HOST = "appassets.androidplatform.net"; // نطاق محجوز لهذا، لا يصل إلى الشبكة
    private static final String NET = "/net/";
    private static final int TIMEOUT = 15_000, PHOTO = 1;
    private static final Map<String, String> TYPES = Map.of(
            "html", "text/html", "css", "text/css", "mjs", "text/javascript", "json", "application/json",
            "wasm", "application/wasm", "woff2", "font/woff2");

    private WebView web;
    private ValueCallback<Uri[]> photo;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        open();
    }

    private void open() {
        web = new WebView(this);
        web.setBackgroundColor(getColor(R.color.field));
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setDomStorageEnabled(true);
        web.getSettings().setAllowFileAccess(false);
        web.getSettings().setMediaPlaybackRequiresUserGesture(false); // الصوت يُحسب بعد الضغطة، فيتأخر عنها
        WebView.setWebContentsDebuggingEnabled(BuildConfig.DEBUG);
        web.setWebViewClient(new Pages());
        web.setWebChromeClient(new Photos());
        if (Build.VERSION.SDK_INT >= 30) {
            web.setOnApplyWindowInsetsListener((view, insets) -> {
                var bars = insets.getInsets(WindowInsets.Type.systemBars()
                        | WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
                findViewById(android.R.id.content).setPadding(bars.left, bars.top, bars.right, bars.bottom);
                return WindowInsets.CONSUMED;
            });
        }
        setContentView(web);
        web.loadUrl("https://" + HOST + "/index.html");
    }

    @Override
    protected void onPause() {
        super.onPause();
        web.onPause(); // تصير الصفحة مخفية، فيتوقف ويحفظ
    }

    @Override
    protected void onResume() {
        super.onResume();
        web.onResume();
    }

    @Override
    protected void onDestroy() {
        web.destroy();
        super.onDestroy();
    }

    private class Pages extends WebViewClient {
        @Override
        public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
            Uri url = request.getUrl();
            if (!HOST.equals(url.getHost())) return answer(403, "خارج التطبيق");
            String path = url.getPath();
            if (path.startsWith(NET)) return fetch(request, path.substring(NET.length()));
            try {
                String name = path.substring(1), end = name.substring(name.lastIndexOf('.') + 1);
                String type = TYPES.getOrDefault(end, "application/octet-stream");
                return new WebResourceResponse(type, type.startsWith("text") ? "utf-8" : null, getAssets().open(name));
            } catch (IOException e) {
                return answer(404, "لا يوجد");
            }
        }

        @Override
        public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
            return !HOST.equals(request.getUrl().getHost()); // لا يفتح صفحة غير صفحته
        }

        @Override
        public boolean onRenderProcessGone(WebView view, RenderProcessGoneDetail detail) {
            web.destroy(); // أخذ النظام ذاكرته: يستيقظ من آخر حفظ
            open();
            return true;
        }
    }

    /** طلب بحث يقرؤه زبير. من هنا لا من الصفحة، لأن أكثر المواقع لا تجيب صفحة من نطاق آخر. */
    private WebResourceResponse fetch(WebResourceRequest request, String target) {
        try {
            URL url = new URL(target);
            if (!"https".equals(url.getProtocol()) || !"GET".equals(request.getMethod())) return answer(403, "قراءة عبر https فقط");
            HttpURLConnection http = (HttpURLConnection) url.openConnection();
            http.setConnectTimeout(TIMEOUT);
            http.setReadTimeout(TIMEOUT);
            http.setRequestProperty("User-Agent", "AlMukh/1.0 (Android; personal educational app)");
            String accept = request.getRequestHeaders().get("Accept");
            if (accept != null) http.setRequestProperty("Accept", accept);
            int status = http.getResponseCode();
            if (status >= 300 && status < 400) return answer(502, "تحويل إلى بروتوكول آخر");
            InputStream body = status < 400 ? http.getInputStream() : http.getErrorStream();
            String type = http.getContentType() == null ? "application/octet-stream" : http.getContentType();
            var charset = Pattern.compile("charset=\"?([\\w-]+)").matcher(type);
            if (body == null) body = new ByteArrayInputStream(new byte[0]);
            return new WebResourceResponse(type.split(";")[0].trim(), charset.find() ? charset.group(1) : null, status,
                    http.getResponseMessage() == null || http.getResponseMessage().isEmpty() ? "-" : http.getResponseMessage(),
                    Map.of("Cache-Control", "no-store"), body);
        } catch (IOException | IllegalArgumentException e) {
            return answer(504, "لا شبكة"); // ولو أُعيد null لطلب WebView العنوان نفسه من الشبكة
        }
    }

    private static WebResourceResponse answer(int status, String text) {
        return new WebResourceResponse("text/plain", "utf-8", status, "-", Map.of(),
                new ByteArrayInputStream(text.getBytes(StandardCharsets.UTF_8)));
    }

    private class Photos extends WebChromeClient {
        @Override
        public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> done, FileChooserParams params) {
            if (photo != null) photo.onReceiveValue(null);
            photo = done;
            try {
                startActivityForResult(params.createIntent(), PHOTO);
                return true;
            } catch (ActivityNotFoundException e) {
                photo = null;
                return false;
            }
        }
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request != PHOTO || photo == null) return;
        photo.onReceiveValue(WebChromeClient.FileChooserParams.parseResult(result, data));
        photo = null;
    }
}
