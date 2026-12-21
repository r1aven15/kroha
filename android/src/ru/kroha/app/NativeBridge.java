package ru.kroha.app;

import android.app.Activity;
import android.content.ContentValues;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.provider.MediaStore;
import android.util.Base64;
import android.util.Log;
import android.webkit.JavascriptInterface;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Мост между страницей и телефоном.
 *
 * Страница в браузере не может сходить на чужой сайт (CORS), а приложение может:
 * здесь нет ограничений браузера, поэтому ссылки читаются напрямую.
 */
public class NativeBridge {

    private static final String TAG = "Kroha";
    private static final int MAX_BYTES = 8 * 1024 * 1024;
    private static final Pattern META_CHARSET =
            Pattern.compile("charset\\s*=\\s*[\"']?([\\w-]+)", Pattern.CASE_INSENSITIVE);

    private final Activity activity;

    NativeBridge(Activity activity) {
        this.activity = activity;
    }

    @JavascriptInterface
    public boolean available() {
        return true;
    }

    /** Тело страницы как текст. Пустая строка — не получилось, страница сама попробует читалки. */
    @JavascriptInterface
    public String fetchText(String url) {
        try {
            return get(url);
        } catch (Exception e) {
            Log.w(TAG, "fetchText " + url + ": " + e);
            return "";
        }
    }

    /** Сохранить файл (base64) в «Загрузки». Возвращает путь для тоста или "". */
    @JavascriptInterface
    public String saveFile(String name, String base64, String mime) {
        try {
            byte[] data = Base64.decode(base64, Base64.DEFAULT);
            String safe = name.replaceAll("[^\\w.\\-]+", "_");
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                ContentValues values = new ContentValues();
                values.put(MediaStore.MediaColumns.DISPLAY_NAME, safe);
                values.put(MediaStore.MediaColumns.MIME_TYPE,
                        mime == null || mime.isEmpty() ? "text/plain" : mime);
                values.put(MediaStore.MediaColumns.RELATIVE_PATH,
                        Environment.DIRECTORY_DOWNLOADS + "/Kroha");
                Uri uri = activity.getContentResolver()
                        .insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values);
                if (uri == null) {
                    return "";
                }
                try (OutputStream out = activity.getContentResolver().openOutputStream(uri)) {
                    if (out == null) {
                        return "";
                    }
                    out.write(data);
                }
                return "Загрузки/Kroha/" + safe;
            }
            File dir = activity.getExternalFilesDir(null);
            File target = new File(dir, safe);
            try (FileOutputStream out = new FileOutputStream(target)) {
                out.write(data);
            }
            return target.getAbsolutePath();
        } catch (Throwable e) {
            // на старых Android ссылка на MediaStore.Downloads может не разрешиться
            Log.w(TAG, "saveFile: " + e);
            return "";
        }
    }

    private String get(String address) throws IOException {
        HttpURLConnection conn = (HttpURLConnection) new URL(address).openConnection();
        conn.setConnectTimeout(10000);
        conn.setReadTimeout(12000);
        conn.setInstanceFollowRedirects(true);
        conn.setRequestProperty("User-Agent",
                "Mozilla/5.0 (Linux; Android) AppleWebKit/537.36 (KHTML, like Gecko) Kroha/1.0");
        conn.setRequestProperty("Accept", "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5");
        conn.setRequestProperty("Accept-Language", "ru,en;q=0.8");
        int code = conn.getResponseCode();
        if (code >= 400) {
            throw new IOException("HTTP " + code);
        }
        ByteArrayOutputStream buffer = new ByteArrayOutputStream();
        try (InputStream in = conn.getInputStream()) {
            byte[] chunk = new byte[16384];
            int read;
            while ((read = in.read(chunk)) > 0) {
                buffer.write(chunk, 0, read);
                if (buffer.size() > MAX_BYTES) {
                    break;
                }
            }
        }
        byte[] body = buffer.toByteArray();
        return new String(body, charsetOf(conn.getContentType(), body));
    }

    /** Кодировку берём из заголовка, иначе из <meta charset> — иначе кириллица станет мусором. */
    private Charset charsetOf(String contentType, byte[] body) {
        String name = null;
        if (contentType != null) {
            Matcher m = META_CHARSET.matcher(contentType);
            if (m.find()) {
                name = m.group(1);
            }
        }
        if (name == null) {
            String head = new String(body, 0, Math.min(body.length, 4096), StandardCharsets.ISO_8859_1);
            Matcher m = META_CHARSET.matcher(head);
            if (m.find()) {
                name = m.group(1);
            }
        }
        if (name != null) {
            try {
                return Charset.forName(name);
            } catch (Exception ignored) {
                // неизвестная кодировка — читаем как utf-8
            }
        }
        return StandardCharsets.UTF_8;
    }
}
