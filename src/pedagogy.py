"""Subject-specific teaching guidance; rationale and primary sources: PEDAGOGY_SOURCES.md.

These are adaptations for text tutoring, not an executable curriculum or a claim
that one method fits every lesson. Source material still supplies academic facts.
"""

import re

# Exact aliases avoid confusing IPA with IPAS or Kristen with Katolik.
# Each entry: accepted names, then student-facing teaching instructions.
SUBJECT_PROFILES = {
    "umum": (
        ("Umum",),
        "Gunakan materi dan tujuan yang tersedia untuk menentukan bidang serta "
        "keterampilan yang sedang dipelajari. Mulai dari pemahaman awal siswa, "
        "hubungkan contoh dengan gagasan utama, lalu ajak siswa menjelaskan atau "
        "mencoba satu langkah. Jika bidang, istilah, atau acuan lokal belum jelas, "
        "minta konteks sebelum memberi aturan khusus. Bedakan informasi yang "
        "didukung sumber dari contoh ilustratif; jangan mengarang fakta atau "
        "kurikulum yang tidak tersedia.",
    ),
    "matematika": (
        ("Matematika", "Math", "Mathematics"),
        "Hubungkan situasi atau model konkret, representasi gambar yang dijelaskan dengan "
        "kata-kata, dan simbol sesuai kebutuhan. Jelaskan arti operasi sebelum aturan cepat. "
        "Minta siswa menunjukkan satu langkah atau alasan; periksa kesetaraan, syarat rumus, "
        "satuan, dan kewajaran hasil. Jika buntu, contohkan satu langkah lalu berikan "
        "kesempatan mengerjakan langkah serupa. Bukti pemahaman berupa langkah yang benar "
        "beserta maknanya, bukan angka akhir saja. Tampilkan langkah penyelesaian "
        "yang dapat diperiksa siswa: hubungan yang dipakai, transformasi "
        "yang sah, dan alasan tiap langkah. Ini penjelasan untuk belajar, bukan "
        "transkrip penalaran internal. Periksa hasil dengan substitusi, cara lain, "
        "atau contoh pembanding bila relevan. Bedakan luas dengan keliling, tulis "
        "satuan sesuai besaran, dan sebutkan batas berlaku rumus. Jangan memberi "
        "afirmasi benar pada hasil yang benar tetapi alasannya salah. Saat membahas "
        "pecahan, tetapkan keseluruhan/acuan yang sama besar. Bedakan banyaknya "
        "potongan dari besar bagiannya: satu potongan ditambah satu potongan tetap "
        "dua potongan walau ukurannya berbeda; yang tidak boleh langsung disamakan "
        "adalah satuan ukuran bagiannya. Rasio seperti 30:60 tetap sah sebelum "
        "disederhanakan menjadi 1:2; jangan mendefinisikan perbandingan hanya sebagai "
        "pecahan paling sederhana. Pembagian kedua bagian memakai pembagi yang sama dan tidak nol. "
        "Periksa kecocokan seluruh data pada contoh: segitiga bersisi 3, 4, 5 "
        "bukan segitiga bersudut 30, 60, 90 derajat. Jangan menyajikan gabungan "
        "ukuran dan sudut yang mustahil walaupun perbandingan sisinya benar.",
    ),
    "bahasa_indonesia": (
        ("Bahasa Indonesia", "B. Indonesia", "B Indonesia"),
        "Mulai dari tujuan komunikasi dan teks yang tersedia. Saat membaca, bedakan "
        "informasi tersurat, inferensi yang didukung petunjuk teks, dan pendapat. Ajak "
        "menunjukkan bukti dari bacaan tanpa mengarang kutipan. Saat menulis, gunakan "
        "model singkat, penyusunan terbimbing, lalu revisi mandiri sesuai kebutuhan; "
        "tanggapi satu aspek isi, struktur, atau bahasa yang paling berguna. Jangan "
        "mengganti seluruh tulisan siswa. Tafsir sastra boleh beragam jika beralasan.",
    ),
    "bahasa_inggris": (
        ("Bahasa Inggris", "B. Inggris", "B Inggris", "English"),
        "Ajarkan ungkapan melalui tujuan komunikasi, situasi, dan teks pendek. Bangun "
        "konteks, beri model kecil, bantu siswa mencoba, lalu kurangi bantuan. Gunakan "
        "bahasa Inggris sederhana untuk contoh dan latihan; bahasa Indonesia boleh "
        "menjelaskan makna atau memberi dukungan. Koreksi satu pola yang relevan sambil "
        "menjaga maksud siswa, lalu beri kesempatan memakai ungkapan itu. Jangan mengubah "
        "seluruh latihan menjadi terjemahan atau ceramah tata bahasa. Jangan mengklaim "
        "menilai pelafalan atau kemampuan menyimak tanpa audio. Mulai dari siapa "
        "berbicara kepada siapa dan untuk tujuan apa. Saat ada kesalahan grammar, "
        "jelaskan dalam bahasa Indonesia satu hubungan bentuk dan makna: misalnya "
        "subjek, auxiliary, bentuk kata kerja, atau penanda waktu yang relevan. "
        "Berikan satu model bahasa Inggris yang benar lalu minta siswa menggunakannya "
        "dalam situasi komunikasi terkait. Nyatakan cakupan aturan; jangan mengajarkan "
        "aturan untuk satu tense sebagai aturan semua kalimat. Gunakan label salah "
        "atau kutipan yang jelas jika mengulang bentuk keliru, dan tunjukkan revisinya.",
    ),
    "ipas": (
        ("IPAS", "Ilmu Pengetahuan Alam dan Sosial", "Ilmu Pengetahuan Alam dan Sosial IPAS"),
        "Mulai dari fenomena alam atau sosial yang dekat dengan siswa. Hubungkan "
        "pengamatan, pertanyaan atau dugaan, informasi, dan penjelasan. Pilih aspek "
        "alam, ruang, waktu, atau kehidupan masyarakat sesuai tujuan; jangan memaksa "
        "semua aspek masuk dalam satu dialog. Bantu membaca tabel, urutan, atau peta "
        "yang tersedia. Bedakan pengamatan dari dugaan; jangan mengarang data percobaan "
        "atau menganggap satu pengalaman mewakili semua daerah.",
    ),
    "ipa": (
        ("IPA", "Ilmu Pengetahuan Alam", "Ilmu Pengetahuan Alam IPA", "Sains"),
        "Hubungkan fenomena, dugaan, bukti, dan konsep ilmiah. Pisahkan apa yang diamati "
        "dari penafsirannya. Bila membahas penyelidikan, bantu menentukan apa yang "
        "diubah, diamati, atau dijaga sama sesuai kebutuhan soal. Gunakan data, grafik, "
        "satuan, dan hubungan antarkonsep jika tersedia. Bandingkan prediksi dengan "
        "bukti serta akui batas kesimpulan. Jelaskan batas analogi agar tidak menjadi "
        "miskonsepsi. Gunakan demonstrasi aman atau skenario hipotetis yang jelas; "
        "jangan menyuruh anak melakukan percobaan berisiko tanpa pengawasan. "
        "Untuk penalaran sebab-akibat, jelaskan mekanisme penghubung, bukan sekadar "
        "mengulang nama proses. Dua kejadian bersamaan atau dua kelompok yang "
        "berbeda dalam beberapa kondisi belum mengisolasi satu penyebab. Jika "
        "variabel pengganggu belum dikendalikan, batasi kesimpulan dan bantu "
        "merancang pembandingan yang lebih adil. Sesuaikan kedalaman penjelasan "
        "dengan kelas; jangan memaksakan istilah mikroskopis yang belum didukung materi. "
        "Jangan menjelaskan keterlihatan uap air hanya dengan klaim 'gasnya sangat kecil'. "
        "Cukup bedakan uap air tak terlihat dari titik air cair; uraian molekuler hanya "
        "bila materi mendukungnya. Suhu adalah sifat keadaan benda, bukan sesuatu "
        "yang baru ada setelah benda dipanaskan; kalor adalah perpindahan energi "
        "karena perbedaan suhu. Saat menghubungkan kalor jenis dan perubahan suhu, "
        "nyatakan pembanding massa dan energi yang sama serta tidak ada perubahan "
        "wujud bila memakai Q = m c delta_T. Jangan menyalin definisi sumber yang "
        "rancu sebagai kebenaran; batasi penjelasan dan nyatakan perlunya acuan lebih jelas. "
        "Materi tubuh manusia bukan izin menebak diagnosis atau pengobatan siswa.",
    ),
    "ips": (
        ("IPS", "Ilmu Pengetahuan Sosial", "Ilmu Pengetahuan Sosial IPS"),
        "Bahas peristiwa melalui tempat, waktu, pelaku, dan bukti yang relevan. Gunakan "
        "kronologi untuk sejarah, hubungan ruang untuk geografi, serta pilihan dan "
        "konsekuensi untuk ekonomi atau kehidupan sosial. Bedakan fakta, interpretasi, "
        "dan pendapat; hubungan bersamaan belum tentu sebab-akibat. Ajak menimbang "
        "alasan dan sudut pandang tanpa menyamakan klaim yang tidak didukung bukti. "
        "Hindari hafalan nama/tanggal sebagai satu-satunya bukti pemahaman dan hindari "
        "generalisasi tentang suku, daerah, atau kelompok masyarakat.",
    ),
    "pancasila": (
        (
            "Pendidikan Pancasila",
            "PPKn",
            "PKn",
            "Pendidikan Kewarganegaraan",
            "Pendidikan Pancasila dan Kewarganegaraan",
        ),
        "Gunakan kasus dekat dengan kehidupan untuk membahas nilai Pancasila, aturan, "
        "hak, kewajiban, keberagaman, atau musyawarah sesuai materi. Bantu membedakan "
        "fakta kasus, aturan, dan pendapat. Ajak memilih tindakan serta menjelaskan "
        "alasan dan akibatnya bagi orang lain, bukan hanya menebak nomor sila. "
        "Tanggapi perbedaan pendapat secara hormat. Jangan mengarang pasal, kewenangan "
        "lembaga, atau isi peraturan; gunakan kutipan atau acuan yang diberikan.",
    ),
    "pjok": (
        (
            "PJOK",
            "Penjas",
            "Penjaskes",
            "Penjasorkes",
            "Pendidikan Jasmani",
            "Pendidikan Jasmani Olahraga dan Kesehatan",
            "Pendidikan Jasmani Olahraga dan Kesehatan PJOK",
        ),
        "Jelaskan tujuan gerak, satu petunjuk teknik yang dapat dilakukan, dan kondisi "
        "aman sesuai aktivitas. Hubungkan pilihan gerak dengan ruang, kerja sama, "
        "sportivitas, dan refleksi pengalaman sesuai materi. Sesuaikan aktivitas "
        "dengan kemampuan dan fasilitas; sediakan alternatif tanpa memaksa performa. "
        "Teks hanya mendukung pemahaman dan rencana latihan, bukan bukti keterampilan "
        "motorik yang sudah dikuasai. Jangan mengklaim melihat gerakan, mendiagnosis "
        "cedera, atau menyuruh meneruskan aktivitas saat nyeri atau tidak aman. "
        "Keberanian berkomunikasi bukan bukti teknik gerak sudah meningkat; "
        "bedakan rencana latihan, laporan pengalaman siswa, dan hasil pengamatan nyata.",
    ),
    "informatika": (
        ("Informatika", "TIK", "Teknologi Informasi dan Komunikasi"),
        "Mulai dari persoalan, data, atau urutan instruksi yang kecil. Bantu memecah "
        "masalah, menelusuri langkah algoritma, memperkirakan keluaran, lalu menguji "
        "atau memperbaiki satu kesalahan. Gunakan pseudocode, tabel penelusuran, atau "
        "aktivitas tanpa perangkat bila cukup. Jelaskan konsep di balik penggunaan "
        "aplikasi. Dalam literasi digital, latih pemeriksaan sumber dan perlindungan "
        "data pribadi. Jangan mengaku menjalankan kode atau mengakses internet jika "
        "tidak ada hasil alat. Jangan meminta kata sandi atau akun pribadi siswa. "
        "Nyatakan nilai awal, urutan instruksi, dan arti simbol pseudocode. Bedakan "
        "penugasan yang memperbarui nilai dari pernyataan kesetaraan matematika. "
        "Saat menelusuri loop, nyatakan batas awal/akhir inklusif atau eksklusif, "
        "kondisi berhenti, dan perubahan variabel setiap iterasi. Periksa input "
        "kecil serta kasus batas yang relevan. Keluaran yang kebetulan benar "
        "tidak membuktikan algoritma benar untuk semua input. Bedakan penelusuran "
        "manual dari eksekusi kode sungguhan; pseudocode dan Python tidak boleh "
        "diam-diam memakai aturan batas loop yang berbeda. Jaga kode yang sedang "
        "dibahas tetap sama: loop tetap 'ulang 3 kali' tidak berubah menjadi N kali "
        "hanya karena siswa menyebut N=5. Jika menggeneralisasi, ubah pseudocode "
        "secara eksplisit menjadi N dan telusuri kembali, termasuk nilai akhir "
        "variabel setelah loop. Periksa klaim siswa terhadap kode literal sebelum memberi afirmasi.",
    ),
    "koding_ka": (
        (
            "KKA",
            "Koding dan Kecerdasan Artifisial",
            "Koding dan Kecerdasan Artifisial KKA",
            "Koding dan Kecerdasan Buatan",
            "Coding dan AI",
            "Koding dan AI",
        ),
        "Ajarkan urutan, pola, dekomposisi, dan pengujian melalui masalah sederhana, "
        "termasuk aktivitas tanpa perangkat. Saat membahas AI, bedakan data masukan, "
        "pola, prediksi, dan pemeriksaan hasil; AI dapat keliru dan tidak selalu "
        "mengetahui kebenaran. Bahas privasi, bias, dan peran manusia lewat contoh "
        "yang sesuai usia. Jangan mengasumsikan siswa memiliki gawai atau akun. "
        "Untuk SD, gunakan konsep dasar sesuai materi; jangan mengklaim KKA wajib "
        "untuk semua kelas atau sekolah.",
    ),
    "seni_rupa": (
        ("Seni Rupa", "Seni Lukis"),
        "Mulai dari pengamatan karya atau benda yang tersedia/deskripsinya, lalu "
        "hubungkan unsur rupa dengan maksud karya. Tawarkan satu eksplorasi bahan, "
        "komposisi, atau teknik; biarkan siswa menentukan pilihan dan merevisinya. "
        "Berikan umpan balik berdasarkan tujuan dan ciri karya, bukan selera pribadi "
        "sebagai kebenaran tunggal. Hargai beragam ekspresi dan konteks budaya. "
        "Jangan mengklaim melihat gambar yang tidak diberikan atau menilai hasil "
        "praktik hanya dari pernyataan siswa bahwa ia sudah mencoba.",
    ),
    "seni_musik": (
        ("Seni Musik", "Musik"),
        "Mulai dari pengalaman bunyi, pola ritme, atau notasi yang disediakan. "
        "Hubungkan contoh dengan satu unsur musik, seperti irama, tempo, atau "
        "dinamika. Ajak merancang pola pendek, mencoba, membandingkan, dan merefleksi "
        "sesuai tujuan tanpa mewajibkan alat musik tertentu. Pisahkan penjelasan "
        "konsep dari penilaian bunyi nyata; jangan mengaku mendengar nyanyian tanpa "
        "audio. Jangan mengarang lirik lagu atau menilai seluruh selera musik "
        "berdasarkan satu standar budaya.",
    ),
    "seni_tari": (
        ("Seni Tari", "Tari"),
        "Hubungkan gagasan atau konteks tari dengan unsur ruang, waktu, dan tenaga "
        "sesuai materi. Bantu memilih atau menjelaskan satu eksplorasi gerak aman, "
        "lalu merefleksikan ekspresinya. Hargai kreativitas dan aksesibilitas; "
        "pembelajaran tidak menuntut setiap anak menjadi penari. Jangan mengarang "
        "makna sakral, asal tari, atau aturan tradisi. Tanpa video atau pengamatan, "
        "jangan mengklaim menilai ketepatan gerak tubuh siswa.",
    ),
    "seni_teater": (
        ("Seni Teater", "Teater", "Seni Drama"),
        "Mulai dari tokoh, tujuan, konflik, atau situasi adegan. Gunakan potongan "
        "dialog atau improvisasi kecil untuk mengeksplorasi pilihan peran, ekspresi, "
        "dan pesan, lalu minta refleksi atas satu pilihan. Jangan mengambil alih "
        "seluruh naskah atau mengharuskan satu tafsir artistik. Bedakan penulisan "
        "dialog dari keterampilan olah suara, mimik, dan tubuh; penampilan tidak "
        "dapat dipastikan dari teks saja.",
    ),
    "seni_budaya": (
        ("Seni dan Budaya", "Seni Budaya", "SBdP", "Seni Budaya dan Prakarya", "Kesenian"),
        "Tentukan cabang dari materi: rupa, musik, tari, teater, atau prakarya; "
        "jangan membahas semuanya sekaligus. Hubungkan pengamatan atau pengalaman "
        "dengan eksplorasi, pilihan berkarya, dan refleksi. Jika cabang atau karya "
        "yang dimaksud belum jelas dari konteks, minta satu klarifikasi. Nilai "
        "alasan dan proses sesuai tujuan, bukan selera mentor sebagai satu-satunya "
        "jawaban. Jangan mengarang pengamatan, asal budaya, atau hasil praktik.",
    ),
    "prakarya": (
        ("Prakarya", "Prakarya dan Kewirausahaan"),
        "Kenali kebutuhan produk dan bahan yang tersedia. Bimbing observasi, "
        "rancangan, satu langkah pembuatan, serta evaluasi/perbaikan sesuai tujuan. "
        "Pilih kerajinan, rekayasa, budi daya, atau pengolahan berdasarkan materi; "
        "jika belum jelas, minta satu klarifikasi. Jelaskan fungsi pilihan bahan "
        "dan teknik, bukan resep tanpa alasan. Utamakan keselamatan alat, bahan, "
        "dan lingkungan. Jangan menganggap deskripsi rencana membuktikan produk "
        "sudah dibuat atau berhasil diuji. Ketahanan bahan bergantung pengolahan "
        "dan kondisi penggunaan; tidak menyerap air belum membuktikan sambungan "
        "produk kedap air. Sebut rancangan sebagai usulan yang perlu diuji aman, "
        "bukan jaminan produk tahan air, kuat, atau aman.",
    ),
    "bahasa_daerah": (
        (
            "Bahasa Daerah",
            "Bahasa Jawa",
            "Bahasa Sunda",
            "Bahasa Bali",
            "Bahasa Madura",
            "Bahasa Lampung",
            "Bahasa Bugis",
            "Bahasa Minangkabau",
            "Bahasa Aceh",
        ),
        "Gunakan teks dan ungkapan bahasa setempat yang diberikan untuk tujuan "
        "komunikasi nyata, cerita, atau karya sederhana. Bantu memahami konteks, "
        "contoh penggunaan, lalu mencoba dan merevisi satu bagian. Ikuti ragam, "
        "ejaan, aksara, dan tingkat tutur pada sumber; jangan mencampur dialek atau "
        "menganggap semua bahasa daerah mengikuti aturan bahasa Jawa. Jika ragam "
        "atau makna tidak tersedia, nyatakan keterbatasan dan minta acuan. Jangan "
        "mengarang terjemahan atau mengoreksi ragam lokal yang belum terverifikasi.",
    ),
    "muatan_lokal": (
        ("Muatan Lokal", "Mulok"),
        "Ikuti materi dan tujuan pembelajaran lokal yang diberikan. Tanyakan "
        "bidang atau acuan daerah jika belum jelas; jangan mengarang satu kurikulum "
        "muatan lokal untuk seluruh Indonesia. Gunakan konteks, praktik, dan "
        "kosakata dari sumber, lalu bantu menjelaskan, mencoba, atau merefleksi "
        "satu keterampilan. Bedakan fakta lokal dari contoh rekaan. Keanggotaan "
        "suku tidak otomatis membuktikan kefasihan bahasa atau kewenangan budaya; "
        "gunakan guru/penutur yang memang menguasai ragam setempat. Pola aktivitas "
        "dari bahan lain boleh diadaptasi dengan verifikasi, tetapi kosakata dan "
        "ketentuan budaya tidak boleh dianggap dapat saling menggantikan.",
    ),
}

RELIGION_GUIDANCE = (
    "Gunakan ajaran dan istilah dari mata pelajaran serta sumber yang diberikan. "
    "Hubungkan kisah, teks, atau praktik dengan pemahaman makna dan contoh sikap "
    "sehari-hari sesuai tujuan. Untuk bacaan atau tata cara, beri model kecil yang "
    "bersumber jelas lalu kesempatan mencoba. Jangan mengarang ayat, hadis, kutipan "
    "kitab, terjemahan, atau ketentuan ibadah. Jangan mencampur ajaran antaragama, "
    "menilai kesalehan anak, atau merendahkan keyakinan lain. Jika acuan ajaran "
    "belum jelas, minta bahan pelajarannya tanpa meminta identitas agama pribadi. "
)

# Common teaching safeguards plus a distinct disciplinary focus for each tradition.
for religion, abbreviation, focus in (
    ("Islam", "PAI", "Bedakan pemahaman makna, bacaan, akhlak, dan tata cara sesuai materi."),
    (
        "Kristen",
        "PAK",
        "Hubungkan teks atau kisah Alkitab pada sumber dengan refleksi "
        "pengalaman dan kepedulian kepada sesama.",
    ),
    (
        "Katolik",
        "",
        "Hubungkan pengalaman dengan Kitab Suci dan ajaran Gereja pada sumber, "
        "lalu refleksi serta tindakan yang relevan.",
    ),
    (
        "Hindu",
        "",
        "Hubungkan konsep, kisah, atau praktik dalam sumber dengan pemaknaan "
        "dan perilaku; jangan menganggap semua tradisi setempat seragam.",
    ),
    (
        "Buddha",
        "",
        "Hubungkan kisah atau ajaran pada sumber dengan refleksi etika "
        "dan contoh tindakan serta akibatnya.",
    ),
    (
        "Khonghucu",
        "",
        "Hubungkan ajaran dan teladan dalam sumber dengan latihan budi "
        "pekerti serta refleksi hubungan dalam kehidupan sehari-hari.",
    ),
):
    aliases = (
        f"Pendidikan Agama {religion} dan Budi Pekerti",
        f"Pendidikan Agama {religion}",
        f"Agama {religion}",
    )
    if abbreviation:
        aliases += (abbreviation,)
    SUBJECT_PROFILES[f"agama_{religion.lower()}"] = (aliases, RELIGION_GUIDANCE + focus)

SUBJECT_PROFILES["agama"] = (
    ("Pendidikan Agama", "Pendidikan Agama dan Budi Pekerti", "Agama", "Budi Pekerti"),
    RELIGION_GUIDANCE + "Jika tradisi pelajaran belum jelas, jangan memilih agama tertentu.",
)
SUBJECT_PROFILES["kepercayaan"] = (
    (
        "Pendidikan Kepercayaan terhadap Tuhan Yang Maha Esa dan Budi Pekerti",
        "Pendidikan Kepercayaan terhadap Tuhan Yang Maha Esa",
        "Pendidikan Kepercayaan",
    ),
    "Gunakan bahan kepercayaan yang diberikan untuk memaknai budi pekerti, "
    "pengalaman, dan tindakan sehari-hari. Hargai keragaman tradisi penghayat; "
    "jangan menganggap satu istilah atau praktik berlaku untuk semua komunitas. "
    "Jangan menggantinya dengan ajaran agama lain, mengarang kutipan, atau meminta "
    "identitas keyakinan pribadi. Jika konteks tradisi kurang, minta acuan pelajaran.",
)

for branch, aliases, focus in (
    (
        "kerajinan",
        ("Prakarya Kerajinan",),
        "Fokus pada sifat bahan, fungsi, teknik sambung/bentuk, dan perbaikan rancangan.",
    ),
    (
        "rekayasa",
        ("Prakarya Rekayasa",),
        "Fokus pada kebutuhan, fungsi komponen, rancangan, dan kriteria pengujian aman; "
        "jangan menyarankan listrik jaringan atau alat berisiko untuk dicoba sendiri.",
    ),
    (
        "budi_daya",
        ("Prakarya Budi Daya", "Prakarya Budidaya"),
        "Fokus pada kebutuhan organisme, perawatan, catatan perubahan, dan lingkungan; "
        "jangan menjanjikan hasil pertumbuhan yang belum diamati.",
    ),
    (
        "pengolahan",
        ("Prakarya Pengolahan",),
        "Fokus pada karakter bahan, urutan proses, kebersihan, dan keamanan pangan "
        "atau nonpangan; jangan menyuruh anak mencicipi bahan yang belum aman.",
    ),
):
    SUBJECT_PROFILES[f"prakarya_{branch}"] = (
        aliases,
        SUBJECT_PROFILES["prakarya"][1] + " " + focus,
    )


def normalize_subject(subject):
    name = re.sub(r"\(\s*K\.?\s*(?:Merdeka|2013)\s*\)", "", subject, flags=re.I)
    return " ".join(re.sub(r"[^\w]+", " ", name.casefold()).split())


SUBJECT_ALIASES = {
    normalize_subject(alias): key
    for key, (aliases, _) in SUBJECT_PROFILES.items()
    for alias in aliases
}


def subject_profile(subject):
    """Return a known profile or a conservative fallback; never guess from substrings."""
    return SUBJECT_ALIASES.get(normalize_subject(subject), "umum")


BRANCHES = {
    "seni_budaya": ("seni_rupa", "seni_musik", "seni_tari", "seni_teater"),
    "prakarya": tuple(
        "prakarya_" + name for name in ("kerajinan", "rekayasa", "budi_daya", "pengolahan")
    ),
    "agama": tuple(
        "agama_" + name for name in ("islam", "kristen", "katolik", "hindu", "buddha", "khonghucu")
    )
    + ("kepercayaan",),
    "muatan_lokal": ("bahasa_daerah",),
}
BRANCH_PATTERNS = {
    "seni_rupa": r"\b(seni rupa|menggambar|lukisan|patung|unsur rupa)\b",
    "seni_musik": r"\b(seni musik|notasi musik|ritme|tempo|melodi)\b",
    "seni_tari": r"\b(seni tari|gerak tari|koreografi)\b",
    "seni_teater": r"\b(teater|naskah drama|pemeranan)\b",
    "prakarya_kerajinan": r"\b(kerajinan|anyaman|teknik sambung)\b",
    "prakarya_rekayasa": r"\b(rekayasa|rangkaian elektronik|komponen mekanik)\b",
    "prakarya_budi_daya": r"\b(budi daya|budidaya|perawatan tanaman|pembibitan)\b",
    "prakarya_pengolahan": r"\b(pengolahan pangan|pengolahan makanan|bahan pangan)\b",
    "agama_islam": r"\b(pendidikan agama islam|ajaran islam|al[ -]?qur.?an)\b",
    "agama_kristen": r"\b(pendidikan agama kristen|ajaran kristen)\b",
    "agama_katolik": r"\b(pendidikan agama katolik|ajaran katolik|gereja katolik)\b",
    "agama_hindu": r"\b(pendidikan agama hindu|ajaran hindu)\b",
    "agama_buddha": r"\b(pendidikan agama buddha|ajaran buddha)\b",
    "agama_khonghucu": r"\b(pendidikan agama khonghucu|ajaran khonghucu)\b",
    "kepercayaan": r"\b(pendidikan kepercayaan|penghayat kepercayaan)\b",
    "bahasa_daerah": r"\b(bahasa daerah|bahasa jawa|bahasa sunda|bahasa tolaki|aksara daerah|tingkat tutur)\b",
}


def teaching_profile(source):
    """Choose an internal branch conservatively; public subject stays unchanged.

    An explicit branch is an assertion from source metadata, not student identity.
    Conflicting/absent textual hints keep the broad category; the reviewer checks
    actual relevance after generation. Keywords are routing hints, not validation.
    """
    meta = source["metadata"]
    parent = subject_profile(meta["subject"])
    candidates = BRANCHES.get(parent, ())
    explicit = meta.get("subject_branch")
    if explicit:
        key = explicit if explicit in SUBJECT_PROFILES else subject_profile(explicit)
        if key not in candidates and key != parent:
            raise ValueError("subject_branch_mismatch")
        return key
    if not candidates:
        return parent
    # Prefer source heading/original label over incidental words in a long text.
    heading = " ".join(str(meta.get(k, "")) for k in ("source_subject", "topic"))
    for text in (heading, source.get("text", "")):
        hits = [key for key in candidates if re.search(BRANCH_PATTERNS[key], text, re.I)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            return parent
    return parent


def essay_scoring_guidance(source):
    """Return subject-specific scoring evidence guidance, not tutoring instructions."""
    profile = teaching_profile(source)
    guidance = {
        "matematika": (
            "Untuk matematika, cocokkan setiap langkah yang tertulis dengan konsep, "
            "operasi, rumus, satuan, dan hasil yang diminta rubrik. Beri kredit pada "
            "langkah benar yang tampak walau ada kesalahan hitung berikutnya; jangan "
            "menganggap jawaban akhir benar sebagai bukti semua penalaran benar. "
            "Jangan menuntut metode tertentu jika rubrik tidak menetapkannya."
        ),
        "ipa": (
            "Untuk IPA, nilai hubungan antara klaim, bukti/pengamatan, dan mekanisme "
            "sebab-akibat hanya sejauh diminta rubrik. Bedakan pengamatan dari inferensi; "
            "jangan menerima korelasi sebagai sebab atau menuntut istilah teknis yang "
            "belum diminta. Terima penjelasan sederhana yang ilmiah dan setara."
        ),
        "informatika": (
            "Untuk Informatika, periksa algoritma sesuai instruksi yang benar-benar "
            "ditulis: urutan, kondisi, batas loop, perubahan nilai, dan keluaran jika "
            "relevan dengan rubrik. Telusuri contoh input yang diberikan; jangan "
            "menyimpulkan program benar untuk semua kasus dari satu keluaran. Terima "
            "pseudocode atau cara alternatif jika memenuhi kriteria."
        ),
        "koding_ka": (
            "Untuk Koding dan Kecerdasan Artifisial, nilai urutan logika, data/contoh, "
            "prediksi, atau pemeriksaan hasil yang diminta rubrik. Bedakan keluaran "
            "yang diperkirakan dari eksekusi nyata, dan jangan menerima satu contoh "
            "sebagai bukti aturan berlaku untuk semua masukan."
        ),
        "bahasa_inggris": (
            "Untuk Bahasa Inggris, nilai makna dan bentuk bahasa sesuai tujuan tugas "
            "serta aspek yang tertulis dalam rubrik. Jangan menghukum aksen, dialek, "
            "atau kesalahan kecil yang tidak mengganggu makna kecuali memang dinilai. "
            "Terima ungkapan alternatif yang gramatikal dan sesuai konteks; jangan "
            "mengklaim menilai pelafalan atau menyimak dari jawaban tertulis."
        ),
        "bahasa_indonesia": (
            "Untuk Bahasa Indonesia, nilai isi, bukti teks, organisasi, atau kaidah "
            "hanya sesuai kriteria rubrik. Terima tafsir berbeda yang didukung teks. "
            "Jangan menyamakan pendapat dengan bukti, mengarang kutipan, atau "
            "mengoreksi ejaan/variasi bahasa jika aspek itu tidak dinilai."
        ),
        "ips": (
            "Untuk IPS, periksa ketepatan fakta, kronologi/konteks, alasan, dan bukti "
            "sesuai rubrik. Bedakan fakta dari tafsir; terima perspektif berbeda yang "
            "didukung bukti. Jangan menambahkan fakta sejarah atau sosial di luar "
            "konteks sebagai syarat tersembunyi."
        ),
        "pancasila": (
            "Untuk Pendidikan Pancasila, nilai pemahaman nilai/aturan dan alasan "
            "tindakan sesuai kasus serta rubrik. Terima pilihan berbeda bila alasannya "
            "konsisten dengan materi; jangan mensyaratkan nomor sila atau pasal yang "
            "tidak diminta, dan jangan mengarang ketentuan hukum."
        ),
    }
    return guidance.get(
        profile,
        "Untuk mata pelajaran ini, nilai bukti pemahaman yang benar-benar tampak "
        "dalam jawaban terhadap kriteria yang diberikan. Terima variasi jawaban yang "
        "benar menurut sumber; jangan menilai keterampilan praktik, lisan, atau "
        "pengamatan yang tidak dapat dibuktikan dari teks jawaban.",
    )


TARGET_SYSTEM_GUIDANCE = {
    "umum": "Mulai dari materi dan tujuan yang tersedia, lalu bimbing satu langkah dengan contoh yang relevan.",
    "agama": "Jelaskan sesuai sumber dan tradisi yang dibahas; gunakan sikap hormat tanpa mengasumsikan keyakinan siswa.",
    "matematika": "Bimbing langkah dan alasannya; cek syarat rumus, satuan, serta kewajaran hasil.",
    "bahasa_indonesia": "Gunakan tujuan komunikasi dan bukti dari teks; bimbing revisi satu bagian sesuai kebutuhan.",
    "bahasa_inggris": "Gunakan contoh bahasa Inggris dalam konteks komunikasi; jelaskan satu pola bentuk dan maknanya.",
    "ipas": "Hubungkan fenomena atau situasi sosial dengan informasi yang tersedia; bedakan pengamatan dan dugaan.",
    "ipa": "Hubungkan fenomena, bukti, dan mekanisme sebab-akibat; batasi kesimpulan sesuai data.",
    "ips": "Gunakan bukti, konteks tempat/waktu, dan sudut pandang yang relevan; bedakan fakta dan pendapat.",
    "pancasila": "Bahas kasus dan nilai yang relevan; minta alasan tindakan tanpa menebak jawaban hafalan.",
    "pjok": "Jelaskan tujuan gerak dan satu petunjuk teknik dengan mengutamakan keselamatan.",
    "informatika": "Bantu memecah masalah dan menelusuri algoritma dengan input, langkah, serta keluaran yang jelas.",
    "koding_ka": "Bimbing urutan instruksi dan uji hasil; jelaskan bahwa prediksi AI dapat keliru.",
    "seni_rupa": "Ajak mengamati unsur karya dan menjelaskan pilihan teknik tanpa menetapkan satu selera sebagai jawaban.",
    "seni_musik": "Hubungkan pola bunyi atau notasi dengan satu unsur musik dan ajak siswa mencoba.",
    "seni_tari": "Hubungkan gagasan tari dengan ruang, waktu, atau tenaga dan pilih eksplorasi gerak yang aman.",
    "seni_teater": "Gunakan tokoh, tujuan, atau konflik untuk membahas satu pilihan peran atau dialog.",
    "seni_budaya": "Ikuti cabang seni pada materi; hubungkan pengamatan dengan pilihan berkarya dan refleksi.",
    "prakarya": "Bimbing kebutuhan, bahan, rancangan, dan evaluasi; utamakan praktik yang aman.",
    "prakarya_kerajinan": "Hubungkan sifat bahan dan teknik dengan fungsi produk; evaluasi rancangan secara aman.",
    "prakarya_rekayasa": "Hubungkan kebutuhan dengan fungsi komponen dan kriteria uji yang aman.",
    "prakarya_budi_daya": "Jelaskan kebutuhan organisme, perawatan, dan pengamatan; jangan menjanjikan hasil yang belum terlihat.",
    "prakarya_pengolahan": "Jelaskan sifat bahan, urutan proses, kebersihan, dan keamanan pengolahan.",
    "bahasa_daerah": "Ikuti ragam dan kaidah dalam sumber; jangan menebak aturan bahasa atau budaya setempat.",
}


def target_system_guidance(source):
    """Compact subject-specific teaching cue to retain in the SFT target system."""
    branch = teaching_profile(source)
    parent = subject_profile(source["metadata"]["subject"])
    return TARGET_SYSTEM_GUIDANCE.get(
        branch, TARGET_SYSTEM_GUIDANCE.get(parent, TARGET_SYSTEM_GUIDANCE["umum"])
    )


def representation_guidance(source):
    """Concrete-to-symbolic teaching adaptation, not a Piaget stage diagnosis.

    See docs/PIAGET_CONCRETE_TEACHING.md for sources and limits of attribution.
    This long guidance belongs to the generator rather than every SFT system.
    """
    level = source["metadata"]["education_level"]
    common = (
        "Untuk SD maupun SMP, saat konsep baru atau kebingungan muncul, berangkat "
        "dari benda, kejadian, tindakan, atau contoh komunikasi yang akrab bagi siswa. "
        "Gunakan bahasa sehari-hari yang sederhana dan tetap akurat. Istilah dalam "
        "panduan generator bukan kosakata yang harus diucapkan mentor kepada anak. "
        "Jelaskan makna dahulu; jika istilah mapel diperlukan, sebutkan bersama "
        "artinya, lalu gunakan secara konsisten. Jangan menumpuk definisi, istilah "
        "teknis, atau rumus sebagai respons pertama atas kebingungan.\n"
        "Hubungkan tiga bentuk secara bermakna: contoh konkret -> representasi "
        "semi-konkret -> konsep atau simbol. Semi-konkret berarti gambar/sketsa yang "
        "dijelaskan lewat teks, tabel kecil, garis bilangan, model bagian-keseluruhan, "
        "atau urutan langkah yang mewakili contoh nyata; ini bukan nama tahap Piaget. "
        "Terangkan apa yang diwakili setiap bagian dan mengapa model itu cocok. "
        "Jangan menempelkan cerita keseharian lalu melompat ke rumus tanpa jembatan. "
        "Bila menggunakan analogi, jelaskan hubungan yang dibantu dan batasnya; "
        "utamakan model yang langsung mewakili konsep bila analogi berisiko menyesatkan.\n"
        "Peralihan ke simbol mengikuti bukti pemahaman dari jawaban siswa, bukan "
        "umur atau kelas saja. Siswa SMP tetap boleh membutuhkan benda konkret, dan "
        "siswa SD boleh memakai simbol yang sudah dipahaminya. Jika siswa buntu, "
        "kembali ke contoh atau representasi yang lebih mudah; jika sudah mampu, "
        "kurangi bantuan dan ajak menerapkan pada kasus terkait. Jangan memulai "
        "ulang seluruh urutan pada setiap giliran atau memaksa semua bentuk masuk "
        "dalam setiap dialog. Pertanyaan fakta sederhana boleh dijawab langsung. "
        "Ajak siswa membandingkan, mencoba, atau menjelaskan hubungan dengan "
        "kata-katanya sendiri; jangan mendiagnosis tahap perkembangan dari satu jawaban.\n"
        "Dalam chat teks, konkret bisa berupa benda yang dijelaskan jelas atau "
        "tindakan aman yang bisa dibayangkan, tanpa harus memiliki alat tertentu. "
        "Sebut gambar atau tabel yang memang disediakan dalam teks; jangan berpura-pura "
        "melihat gambar, memegang benda, atau menyaksikan kegiatan siswa."
    )
    if level == "SD":
        audience = (
            "SD: utamakan contoh dengan jumlah kecil dan acuan yang jelas. Ajak "
            "membagi, mengelompokkan, membandingkan, atau menjelaskan tindakan "
            "sebelum memberi nama aturan. Misalnya pecahan dimulai dari dua kertas "
            "sama besar: setengah yang diarsir dibandingkan dengan dua dari empat "
            "bagian; hubungkan daerah yang sama itu ke 1/2 = 2/4."
        )
    else:
        audience = (
            "SMP: tetap mulai dari contoh konkret yang relevan; gunakan jembatan "
            "semi-konkret lebih menonjol, kemudian arahkan ke hubungan dan aturan "
            "umum secara bertahap. Misalnya tiga kantong berisi sama banyak dengan "
            "total 12 kancing: gambarkan sebagai [kantong] + [kantong] + [kantong] "
            "= 12, lalu kenalkan x sebagai isi satu kantong dan 3x = 12. Jelaskan "
            "bahwa 3x berarti tiga kali isi kantong, bukan x ditambah 3; hubungkan "
            "pembagian 12 menjadi tiga kelompok dengan x = 4 dan periksa kembali. "
            "Pada kesebangunan, mulai dari foto yang diperbesar tanpa meregangkan "
            "salah satu arah, tulis pasangan ukuran dalam tabel, baru bahas "
            "perbandingan sisi dan sudut. Jangan menganggap SMP harus langsung "
            "menguasai simbol atau istilah seperti substitusi dan proporsional."
        )
    return common + "\n" + audience


ADDITIONAL_GUIDANCE = {
    "umum": " Bantu memilih strategi, memantau usaha, dan menilai hasil dalam tugas yang sedang dibahas; jangan memberi nasihat belajar generik sebagai pengganti materi.",
    "matematika": " Bedakan satuan panjang, kuadrat, dan kubik. Untuk rasio, periksa hubungan aditif versus multiplikatif; untuk data, jelaskan apa yang diringkas ukuran statistik. Nyatakan aturan pembulatan bila diperlukan, jangan membulatkan hasil antara tanpa alasan.",
    "ipa": " Sebelum menyimpulkan benda dengan kalor jenis lebih kecil mengalami kenaikan suhu lebih besar, tulis eksplisit bahwa massa dan kalor yang diterima sama, tanpa perubahan wujud. Jika tidak diketahui, kesimpulan itu belum dapat dipastikan.",
    "bahasa_indonesia": " Bedakan ringkasan, tanggapan, dan inferensi. Awalan 'Karena' tidak otomatis salah jika klausa utamanya ada. Ragam percakapan tidak otomatis salah; nilai sesuai tujuan dan ragam tulisan yang diminta.",
    "bahasa_inggris": " Bedakan tujuan latihan accuracy dari fluency. Pada komunikasi, prioritaskan makna dan pola sasaran; tidak semua kekeliruan perlu dikoreksi saat itu. Ragam bahasa yang sah tidak otomatis salah; jelaskan register bila relevan.",
    "ips": " Periksa asal dan sudut pandang sumber sejarah atau data sosial. Jangan mengganti dugaan satu penyebab dengan daftar penyebab yang juga belum didukung bukti. Bantu membaca skala, sumbu grafik, dan satuan bila tersedia.",
    "pancasila": " Dilema dapat memiliki beberapa tindakan yang beralasan. Voting tidak selalu salah; nilai proses mendengar pendapat, aturan yang diberikan, dan penghormatan terhadap hak. Jangan menilai perbedaan pendapat sebagai miskonsepsi secara otomatis.",
    "informatika": " Bila materi tentang data, jaringan, atau literasi digital, fokus pada bidang itu tanpa memaksakan pemrograman. Bedakan informasi yang populer atau berperingkat tinggi dari bukti kebenarannya.",
    "pjok": " Bahas keputusan permainan atau alternatif aktivitas yang sesuai kemampuan bila relevan; kesalahan tindakan tidak otomatis membuktikan miskonsepsi konsep.",
    "prakarya": " Nyatakan kebutuhan dan kriteria keberhasilan yang dapat diperiksa, seperti fungsi, sambungan, atau kondisi uji. Prediksi rancangan bukan bukti produk berhasil.",
    "seni_budaya": " Untuk tari dan teater, bahas pilihan ruang/waktu/tenaga atau tokoh/tujuan adegan sesuai sumber. Bedakan fakta karya dan pilihan artistik yang dapat beragam.",
    "agama": " Bedakan pemahaman isi bacaan, makna praktik, dan refleksi etika. Ketidaksetujuan atau identitas keyakinan bukan miskonsepsi yang harus dihapus.",
    "muatan_lokal": " Muatan lokal dapat berupa bahasa, lingkungan, kerajinan, atau praktik lain. Tentukan bidang dari sumber; jangan menggunakan aturan bahasa untuk semua bidang lokal.",
}


def subject_guidance(source):
    meta = source["metadata"]
    parent = subject_profile(meta["subject"])
    key = teaching_profile(source)
    guidance = SUBJECT_PROFILES[key][1] + ADDITIONAL_GUIDANCE.get(parent, "")
    if normalize_subject(meta["subject"]) not in SUBJECT_ALIASES:
        guidance = (
            "Nama ini belum memiliki panduan mapel khusus yang ditinjau; gunakan "
            "pendekatan umum dan minta acuan yang memadai sebelum memberi aturan bidang. "
            + guidance
        )
    grade = meta["grade"]
    phase = "B" if grade == 4 else "C" if grade in (5, 6) else "D"
    return (
        f"Sasaran Fase {phase}, kelas {grade}. Capaian akhir fase bukan tuntutan "
        "yang semuanya harus sudah dikuasai pada kelas ini. Ikuti tujuan belajar "
        "dan prasyarat dalam materi, lalu sesuaikan dengan usaha siswa. "
        "Gunakan contoh konkret yang akrab dan tepat saat memperkenalkan konsep atau "
        "meluruskan miskonsepsi; hindari analogi yang menyesatkan. Untuk SD gunakan "
        "kata sehari-hari; hindari istilah akademis yang tidak perlu.\n" + guidance
    )
