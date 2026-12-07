# JobGuard arayüz denetimi (Streamlit)

**Karar: Düzeltmelerle hazır.** Çalışıyor ve sayılar kaynakla tutuyor; ama demoda "varsayılan Streamlit" gibi duran ve telefonda sonucu gizleyen birkaç nokta var.

Kapsam: `webapp/streamlit_app.py`, `.streamlit/config.toml`, `src/jobguard/app_logic.py` kod incelemesi. Canlı uygulama ve 375 px ekran görüntüsü bu denetimde açılmadı (uygulama uykuda olabilir, tarayıcı otomasyonu yok); telefon bulguları CSS/yerleşim mantığından çıkarıldı ve işaretli. Kontrast değerleri hesapla bulundu. Hiçbir proje kodu değiştirilmedi.

Sayı kontrolü: 0.63 / 0.04 / 15.654 / 4.689 / 0.744 / 0.676 / 0.713 / 0.17 proje notlarıyla (jobguard.md, viva, video senaryosu) tutuyor. Yanlış sayı yok.

## Kritik

**1. "Hide high-risk" anahtarı sonuçları siliyor, 0 sonuçta ekran boş kalıyor** (`streamlit_app.py:192-230`)
- Neden: `st.button` yalnız tıklanan çalıştırmada True. Sonuçlar gösterildikten sonra anahtarı çevirmek sayfayı yeniden çalıştırır, buton False döner, sonuçlar kaybolur. Videoda bu bozuk görünür. Ayrıca 50 aday da gizlenirse hiçbir mesaj çıkmaz.
- Çözüm: sonucu `st.session_state["matches"]` içine yaz, süzmeyi görüntü sırasında yap; anahtarı sonuç listesinin üstüne koy. `shown == 0` ise `st.info("All top matches are high risk. Turn the filter off to see them.")`.

**2. Telefonda (375 px) sonuç ve ana buton ekran dışında** (`streamlit_app.py:136-181`, `54-66`) (kodtan çıkarım)
- Neden: sütunlar 640 px altında alt alta dizilir. Sıra: başlık + 4 istatistik kartı (2x2) + 3 örnek butonu + 5 alanlı form (~800 px) → "Check posting" düğmesi çok aşağıda, sonuç ondan da aşağıda. Kullanıcı basınca bir şey olmamış sanır.
- Çözüm: (a) istatistik kartlarını mobilde 2 kart göster: `@media (max-width:640px){.jg-stat:nth-child(n+3){display:none}}` ve `.block-container{padding-top:1.5rem}`; (b) sonuç hesaplanınca kaydır: `st.components.v1.html("<script>parent.document.querySelector('.jg-card').scrollIntoView({behavior:'smooth'})</script>", height=0)` (kart öğesine `id` vererek); (c) açıklama alanı `height=200` yerine 140.

## Önemli

**3. Birincil düğme metni AA kontrastını geçmiyor** (`config.toml:4`)
- Neden: `primaryColor #5B8DEF` üstünde Streamlit beyaz yazı kullanır → kontrast yaklaşık 3.2:1 (gerekli 4.5:1). "Check posting" ve "Find matching postings" en önemli iki düğme.
- Çözüm: düğme yazısını koyu yap: `button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButtonprimary"]{color:#0E1117 !important; font-weight:600}` (koyu yazı #5B8DEF üstünde yaklaşık 5.9:1). Renk ailesi değişmez. Sürümde test-id farkı olabilir; `button[kind="primary"]` de ekle.

**4. Sekmeler birbirine benzemiyor; ikinci ve üçüncü sekme bitmemiş duruyor** (`streamlit_app.py:184-266`)
- Sekme 1: iki sütun, çerçeveli form, örnek butonları, boş durum mesajı. Sekme 2: tek sütun, örnek yok, boş durum yok, sonuçlar yalnız butona basınca. Sekme 3: tek parça Markdown duvarı.
- Çözüm: ortak iskelet kullan: başlık satırı (`st.subheader`) + tek cümle açıklama + çerçeveli giriş + sağda/altta sonuç. Sekme 2'ye "Use a sample CV" düğmesi ekle (data analisti örnek metni `examples.json` gibi bir dosyadan) ve sonuç alanında `st.info("Upload or paste a CV, then press Find matching postings.")`. Sekme 3'te sonuç tablosunu `st.dataframe` yerine olduğu gibi tut ama "Method" ve "Results" bölümlerini `st.subheader` ile ayır.

**5. Başlık gerçek başlık değil, "Streamlit'in kendi çerçevesi" görünüyor** (`streamlit_app.py:271-274`, `config.toml`)
- Neden: `.jg-name` bir `div`; sayfada `h1` yok (ekran okuyucu başlık bulamaz). Sağ üstte Deploy/menü, altta "Made with Streamlit" çubuğu görünür.
- Çözüm: `<h1 class="jg-name">JobGuard</h1>` (CSS'te `margin:0`). Çubuğu sadeleştir: `config.toml` → `[client]\ntoolbarMode = "minimal"` ve CSS `footer{visibility:hidden} [data-testid="stDecoration"]{display:none}`. Cloud'un sağ alttaki "Hosted with Streamlit" rozeti kaldırılamaz, bunu videoda kadraj dışında bırak.

**6. Uygulama açılırken ve uykudan uyanırken boş ekran** (`streamlit_app.py:104-120, 284`)
- Neden: `load_predictor()` sekmelerden önce çalışır; sayfada başlıktan sonra yalnız küçük bir spinner var, 1-3 dakika boyunca. Uyku ekranı ("Yes, get this app back up!") Streamlit'in kendi sayfası, değiştirilemez.
- Çözüm: `with st.status("Loading models… first start takes about a minute", expanded=True):` içinde yükle, ya da sekmeleri önce çizip modeli sekme içinde yükle. Demodan 10 dakika önce uygulamayı aç ve bir örnek çalıştır (önbellek ısınır).

**7. En önemli dürüstlük notu en küçük yazıyla gösteriliyor** (`app_logic.py:79-98`, `streamlit_app.py:177-178`)
- Neden: "Known limit: ... PR-AUC 0.17" ve "Empty fields" notları `st.caption` ile 13 px soluk yazı. Sonuç kartının güvenini sınırlayan bilgi bu. Kart "Low risk" derken, şirket profili doluysa modelin zayıf olduğu gerçeği gözden kaçar.
- Çözüm: `note.startswith("Known limit")` için `st.warning`, diğerleri için `st.info`. Karta kalıcı bir satır ekle: "An estimate to help you check, not a verdict." (şu an yalnız sekme 3'te var).

**8. Üst istatistik kartı güven aralığı olmadan tek sayı gösteriyor** (`streamlit_app.py:276`)
- Neden: "0.63" kesin gibi okunur; video senaryosunda aralık 0.48-0.76 diye söyleniyor. Kart ile konuşma tutarsız.
- Çözüm: `<b>0.63</b><span>test PR-AUC, 95% CI 0.48-0.76 (random: 0.04)</span>`. Aralık değerleri notlardaki bootstrap sonucundan (0.476-0.757); yuvarla ama değiştirme. "0 stored" kartı kalsın.

**9. CV sonuçlarında kriptik etiketler** (`streamlit_app.py:223-224`)
- Neden: `dataset label: 0` / `1` ne demek belli değil; `match 63%` kosinüs benzerliği, yüzde olarak "63% doğru eşleşme" gibi okunur.
- Çözüm: `label_text = "labelled fake in dataset" if row["label"] in (1, "1") else "labelled real in dataset"`; `match 63%` yerine `similarity 0.63`. Rozet (risk zonu, model tahmini) ile veri seti etiketi (gerçek bilgi) görsel olarak ayrı dursun: etiketi rozet gibi değil, düz meta metni olarak tut.

**10. Vurgu yalnız renkle anlatılıyor; açıklama başka bir zeminde** (`streamlit_app.py:87-90`, `app_logic.py:157-159`)
- Neden: Kırmızı/yeşil `mark` (WCAG 1.4.1: yalnız renkle bilgi verilmez). Ayrıca açıklama ters çalışıyor gibi okunur: "Red: removing the sentence lowers the risk" ve `risk drop +0.043`.
- Çözüm: `mark.jg-up{text-decoration: underline wavy #E5484D; text-underline-offset:3px}` ve `mark.jg-down{text-decoration: underline dotted #30A46C}`. Metni sadeleştir: "Red = this sentence pushes the risk up. Green = it pushes the risk down." Listede `+0.043` yerine "−0.043 risk if removed" ya da "raises risk by 0.043".

**11. Satırlar çok uzun, sekme 3 okunmuyor** (`streamlit_app.py:56`, `233-266`)
- Neden: `max-width:1180px` içinde tek sütun Markdown 150+ karakter satır; kalite çıtası 45-80. Sekme 2'deki açıklama da aynı.
- Çözüm: `.jg-prose{max-width:720px}` ve sekme 3 / sekme 2 giriş metnini `st.columns([3,1])[0]` içine koy; ya da `st.markdown('<div class="jg-prose">…')` değil, sütun yöntemi (Markdown tablolarını bozmaz).

## Küçük

**12. Sekme adları ve örnek düğmeleri telefonda sığmıyor olabilir** (`streamlit_app.py:141-143, 285`) (çıkarım)
- "Check a posting / Match my CV / How it works" 375 px'te yatay kayar. "Example: Fake posting" gibi uzun etiketler üç sıra tutar.
- Çözüm: sekme adları "Check", "Match CV", "How it works"; düğmeler `"Try: " + label` ve `st.pills`/`st.segmented_control` ile tek satır; yanına "Clear" düğmesi (`on_click` ile alanları boşalt).

**13. Çok küçük yazı** (`streamlit_app.py:66, 81-85`)
- Risk çubuğu etiketleri 0.72rem (~11.5 px) ve %60 saydamlık; alan etiketleri 0.75rem. Kontrast geçiyor (yaklaşık 6:1) ama kalite çıtası gövde ≥16 px; bunlar yardımcı yazı olduğu için en az 0.8rem / opacity 0.75 yap.

**14. Kullanıcı metni Markdown olarak çiziliyor** (`app_logic.py:179`)
- İlan cümlesi `` ` ``, `*`, `<` içeriyorsa "reasons" listesi bozuk görünür (HTML çalışmaz, güvenlik sorunu değil). Çözüm: cümleyi `html.escape` ile `<li>` olarak `unsafe_allow_html=True` ile çiz, ya da Markdown özel karakterlerini kaçır.

**15. Tema ayarı eksik: tek tip varsayılan görünüm** (`config.toml`)
- Yalnız beş renk var; yazı tipi "sans serif", köşe yarıçapı varsayılan, renkler CSS'te sabit (`#161B26`, `#242B3A` tekrar ediyor).
- Çözüm: `config.toml`'a `baseRadius = "medium"`, `borderColor = "#242B3A"` ekle; Streamlit sürümün destekliyorsa `[[theme.fontFaces]]` ile Inter (OFL) ve `headingFont`. CSS değişkenleri için `:root{--jg-surface:#161B26;--jg-line:#242B3A}` tanımla ve sınıflarda kullan. Not: tema `dark` sabit; açık modlu kullanıcı için yedek gerekmiyor, ama bunu README'de söyle.

## Kontrol edilemeyenler
- Canlı uygulama, gerçek 375 px görüntüsü, Lighthouse ve odak halkası: açılmadı (yalnız kod okundu). Telefon maddeleri (2, 12) bu yüzden "çıkarım".
- Streamlit sürümüne bağlı seçiciler (`data-testid` adları, `fontFaces`, `st.pills`): `requirements.txt` sürümüne göre doğrulanmalı.

## Önerilen sıra (demoya 8 gün var)
1 → 2 → 3 → 5 → 7 → 8 → 9 → 4 → geri kalanı. İlk altısı yaklaşık yarım gün.
