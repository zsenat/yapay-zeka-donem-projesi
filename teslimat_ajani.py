# ============================================================
#  Bölge: Kadıköy (İskele - Moda - Fenerbahçe - Kızıltoprak)
#  Bölümler:
#    1) Veriyi okuma (noktalar.csv, yollar.csv)
#    2) Haversine (kuş uçuşu mesafe)
#    3) A* araması
#    4) Genetik algoritma
#    5) Test haritası: Örnekşehir
#    6) Kendi haritam: A* tablosu, mesafe tablosu, GA deneyi, kaba kuvvet
#       (yol uzunlukları yollar.csv'de; Google Haritalar yürüyüş mesafeleri)
#    7) Grafikler
# ============================================================

import csv
import math
import heapq
import random
import itertools
import matplotlib.pyplot as plt

OGRENCI_NO = 2222120124

DEPO = "Depo"
ADRESLER = ["Yeldegirmeni", "Moda", "Stadyum", "Sogutlucesme",
            "Kalamis", "Fenerbahce", "Kiziltoprak", "Feneryolu"]


def noktalari_oku(dosya):
    """noktalar.csv -> {ad: (enlem, boylam)}"""
    koordinat = {}
    with open(dosya, encoding="utf-8") as f:
        for satir in csv.DictReader(f):
            koordinat[satir["ad"]] = (float(satir["enlem"]), float(satir["boylam"]))
    return koordinat


def yollari_oku(dosya):
    """yollar.csv -> komşuluk sözlüğü {a: {b: km}}. Yollar çift yönlü."""
    graf = {}
    with open(dosya, encoding="utf-8") as f:
        for satir in csv.DictReader(f):
            a, b, km = satir["a"], satir["b"], float(satir["km"])
            graf.setdefault(a, {})[b] = km
            graf.setdefault(b, {})[a] = km   # ters yön
    return graf



def haversine(k1, k2):
    R = 6371.0  # Dünya yarıçapı (km)
    enlem1, boylam1 = math.radians(k1[0]), math.radians(k1[1])
    enlem2, boylam2 = math.radians(k2[0]), math.radians(k2[1])
    d_enlem = enlem2 - enlem1
    d_boylam = boylam2 - boylam1
    x = math.sin(d_enlem / 2) ** 2 + math.cos(enlem1) * math.cos(enlem2) * math.sin(d_boylam / 2) ** 2
    return 2 * R * math.asin(math.sqrt(x))


def a_yildiz(graf, baslangic, hedef, h):
    # Sıradaki eleman: (f, düğüm adı, g, yol)
    # f eşitse heapq ikinci alana (ad) bakar -> alfabetik sıra
    sinir = [(h(baslangic), baslangic, 0.0, [baslangic])]
    acilanlar = []          # açılma sırası
    en_iyi_g = {baslangic: 0.0}

    while sinir:
        f, dugum, g, yol = heapq.heappop(sinir)

        if dugum in acilanlar:      # daha önce açıldıysa atla
            continue
        acilanlar.append(dugum)

        if dugum == hedef:          # hedef testi düğüm AÇILIRKEN
            return yol, round(g, 2), acilanlar

        for komsu, km in graf[dugum].items():
            yeni_g = g + km
            if komsu not in acilanlar and yeni_g < en_iyi_g.get(komsu, float("inf")):
                en_iyi_g[komsu] = yeni_g
                heapq.heappush(sinir, (yeni_g + h(komsu), komsu, yeni_g, yol + [komsu]))

    return None, float("inf"), acilanlar   # yol yok


def tur_uzunlugu(birey, mesafe, depo):
    toplam = mesafe[depo][birey[0]]
    for i in range(len(birey) - 1):
        toplam += mesafe[birey[i]][birey[i + 1]]
    toplam += mesafe[birey[-1]][depo]
    return toplam


def rulet_secimi(populasyon, uygunluklar, rng):
    """Uygunluğu (f = 1/uzunluk) büyük olanın seçilme şansı büyük."""
    toplam = sum(uygunluklar)
    r = rng.uniform(0, toplam)
    birikim = 0
    for birey, f in zip(populasyon, uygunluklar):
        birikim += f
        if birikim >= r:
            return birey
    return populasyon[-1]


def sirali_caprazlama(ebeveyn1, ebeveyn2, rng):
    """Order Crossover (OX): ebeveyn1'den bir parça al, kalanları
    ebeveyn2'deki sırasıyla doldur."""
    n = len(ebeveyn1)
    i, j = sorted(rng.sample(range(n), 2))
    cocuk = [None] * n
    cocuk[i:j + 1] = ebeveyn1[i:j + 1]
    kalanlar = [gen for gen in ebeveyn2 if gen not in cocuk]
    for k in range(n):
        if cocuk[k] is None:
            cocuk[k] = kalanlar.pop(0)
    return cocuk


def yer_degistirme_mutasyonu(birey, rng):
    """Rastgele iki genin yerini değiştir."""
    birey = birey[:]
    i, j = rng.sample(range(len(birey)), 2)
    birey[i], birey[j] = birey[j], birey[i]
    return birey


def genetik_algoritma(adresler, mesafe, depo, seed,
                      pop_boyut=50, nesil=200, pc=0.9, pm=0.1):
    rng = random.Random(seed)

    populasyon = []
    for _ in range(pop_boyut):
        birey = adresler[:]
        rng.shuffle(birey)
        populasyon.append(birey)

    en_iyi_gecmis, ortalama_gecmis = [], []

    for _ in range(nesil):
        uzunluklar = [tur_uzunlugu(b, mesafe, depo) for b in populasyon]
        uygunluklar = [1 / u for u in uzunluklar]

        en_iyi_gecmis.append(min(uzunluklar))
        ortalama_gecmis.append(sum(uzunluklar) / len(uzunluklar))

        en_iyi = populasyon[uzunluklar.index(min(uzunluklar))]
        yeni_pop = [en_iyi[:]]

        while len(yeni_pop) < pop_boyut:
            e1 = rulet_secimi(populasyon, uygunluklar, rng)
            e2 = rulet_secimi(populasyon, uygunluklar, rng)
            if rng.random() < pc:
                cocuk = sirali_caprazlama(e1, e2, rng)
            else:
                cocuk = e1[:]
            if rng.random() < pm:
                cocuk = yer_degistirme_mutasyonu(cocuk, rng)
            yeni_pop.append(cocuk)

        populasyon = yeni_pop

    uzunluklar = [tur_uzunlugu(b, mesafe, depo) for b in populasyon]
    en_iyi = populasyon[uzunluklar.index(min(uzunluklar))]
    return en_iyi, round(min(uzunluklar), 2), en_iyi_gecmis, ortalama_gecmis


def mesafe_tablosu(graf, noktalar, h_fonksiyonu_uret):
    """Her nokta çifti için A* ile en kısa yol mesafesi.
    h_fonksiyonu_uret(hedef) -> h fonksiyonu"""
    mesafe = {a: {} for a in noktalar}
    for a, b in itertools.combinations(noktalar, 2):
        _, km, _ = a_yildiz(graf, a, b, h_fonksiyonu_uret(b))
        mesafe[a][b] = km
        mesafe[b][a] = km
    return mesafe


def kaba_kuvvet(adresler, mesafe, depo):
    """Tüm sıralamaları dene (8! = 40320) ve en kısasını bul."""
    en_iyi, en_iyi_uzunluk = None, float("inf")
    for sira in itertools.permutations(adresler):
        u = tur_uzunlugu(list(sira), mesafe, depo)
        if u < en_iyi_uzunluk:
            en_iyi, en_iyi_uzunluk = list(sira), u
    return en_iyi, round(en_iyi_uzunluk, 2)


def tur_yazi(depo, birey):
    return "-".join([depo] + birey + [depo])


def ornekshehir_testi():
    print("=" * 60)
    print("TEST HARİTASI: ÖRNEKŞEHİR")
    print("=" * 60)
    yollar = [("S", "A", 5), ("S", "B", 5), ("A", "C", 4), ("A", "E", 8), ("B", "C", 5),
              ("B", "D", 4), ("C", "E", 4), ("D", "E", 5), ("D", "F", 4), ("E", "G", 5), ("F", "G", 4)]
    graf = {}
    for a, b, km in yollar:
        graf.setdefault(a, {})[b] = km
        graf.setdefault(b, {})[a] = km
    h_degerleri = {"S": 15, "A": 13, "B": 11, "C": 9, "D": 7, "E": 5, "F": 3, "G": 0}

    for ad, h in [("h = kuş uçuşu", lambda n: h_degerleri[n]), ("h = 0", lambda n: 0)]:
        yol, km, acilan = a_yildiz(graf, "S", "G", h)
        print(f"A*, {ad:14s} yol: {'-'.join(yol)}  km: {km}  açılma: {' '.join(acilan)} ({len(acilan)} düğüm)")

    mesafe = mesafe_tablosu(graf, ["S", "A", "B", "F", "G"], lambda hedef: (lambda n: 0))
    birey, uzunluk, _, _ = genetik_algoritma(["A", "B", "F", "G"], mesafe, "S", seed=0)
    print(f"GA turu: {tur_yazi('S', birey)} = {uzunluk} km  (beklenen: 35 km)")
    print()

def kendi_haritam():
    koordinat = noktalari_oku("noktalar.csv")
    graf = yollari_oku("yollar.csv")

    # Veri kontrolü: her yolun km'si iki ucu arasındaki kuş uçuşu mesafeden
    # küçük olmamalı. Küçükse haversine sezgiseli kabul edilebilir olmaz ve
    # A* en kısa yolu garanti edemez.
    sorun = 0
    for a in graf:
        for b, km in graf[a].items():
            if a < b and km < haversine(koordinat[a], koordinat[b]):
                print(f"UYARI: {a}-{b} yolu {km} km, kuş uçuşu mesafeden kısa!")
                sorun += 1
    print("Veri kontrolü:", "sorun yok" if sorun == 0 else f"{sorun} yolda sorun var")

    def h_uret(hedef):
        return lambda n: haversine(koordinat[n], koordinat[hedef])

    print("=" * 60)
    print("KENDİ HARİTAM: KADIKÖY")
    print("=" * 60)
    print(f"{len(koordinat)} nokta, {sum(len(v) for v in graf.values()) // 2} yol\n")

    print("A* sonuçları (depodan her adrese)")
    print(f"{'Adres':14s} {'Yol':55s} {'km':>5s} {'h':>4s} {'h=0':>4s}")
    for adres in ADRESLER:
        yol, km, acilan_h = a_yildiz(graf, DEPO, adres, h_uret(adres))
        _, km0, acilan_0 = a_yildiz(graf, DEPO, adres, lambda n: 0)
        print(f"{adres:14s} {'-'.join(yol):55s} {km:5.2f} {len(acilan_h):4d} {len(acilan_0):4d}")
    print()

    yol, km, acilan = a_yildiz(graf, DEPO, "Fenerbahce", h_uret("Fenerbahce"))
    print("Depo -> Fenerbahce, h = kuş uçuşu, açılma:", " ".join(acilan))
    _, _, acilan = a_yildiz(graf, DEPO, "Fenerbahce", lambda n: 0)
    print("Depo -> Fenerbahce, h = 0,         açılma:", " ".join(acilan))
    print()

 
    noktalar = [DEPO] + ADRESLER
    mesafe = mesafe_tablosu(graf, noktalar, h_uret)

    sonuclar = {}
    for pm in [0.1, 0.0]:
        uzunluklar = []
        print(f"Genetik algoritma, pm = {pm}")
        for i in range(10):
            birey, uzunluk, _, _ = genetik_algoritma(ADRESLER, mesafe, DEPO, seed=OGRENCI_NO + i, pm=pm)
            uzunluklar.append(uzunluk)
            print(f"  seed {OGRENCI_NO + i}: {uzunluk:.2f} km  {tur_yazi(DEPO, birey)}")
        print(f"  En iyi: {min(uzunluklar):.2f} km   Ortalama: {sum(uzunluklar) / 10 + 1e-9:.2f} km\n")
        sonuclar[pm] = uzunluklar


    opt_tur, opt_uzunluk = kaba_kuvvet(ADRESLER, mesafe, DEPO)
    print(f"Kaba kuvvet optimumu: {opt_uzunluk:.2f} km  {tur_yazi(DEPO, opt_tur)}")
    for pm, liste in sonuclar.items():
        kac = sum(1 for u in liste if abs(u - opt_uzunluk) < 1e-6)
        print(f"  pm = {pm}: 10 çalıştırmanın {kac} tanesi optimuma ulaştı")

    return koordinat, graf, mesafe


def tur_yolu(graf, koordinat, depo, birey):
    """Turdaki ardışık noktalar arasındaki gerçek yolları (A* ile) birleştirir."""
    duraklar = [depo] + birey + [depo]
    tam_yol = [depo]
    for a, b in zip(duraklar, duraklar[1:]):
        parca, _, _ = a_yildiz(graf, a, b, lambda n, b=b: haversine(koordinat[n], koordinat[b]))
        tam_yol += parca[1:]
    return tam_yol


def grafikleri_ciz(koordinat, graf, mesafe):
    birey, uzunluk, en_iyi, ortalama = genetik_algoritma(ADRESLER, mesafe, DEPO, seed=OGRENCI_NO)
    plt.figure(figsize=(7, 4))
    plt.plot(en_iyi, label="En iyi")
    plt.plot(ortalama, label="Ortalama")
    plt.xlabel("Nesil")
    plt.ylabel("Tur uzunluğu (km)")
    plt.title(f"Genetik algoritma (seed = {OGRENCI_NO})")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("ga_grafik.png", dpi=150)

   
    plt.figure(figsize=(7, 7))
    for a, komsular in graf.items():
        for b, km in komsular.items():
            if a < b:
                (y1, x1), (y2, x2) = koordinat[a], koordinat[b]
                plt.plot([x1, x2], [y1, y2], color="lightgray", linewidth=2, zorder=1)
                plt.text((x1 + x2) / 2, (y1 + y2) / 2, f"{km}", fontsize=8, color="dimgray",
                         ha="center", va="center", zorder=4,
                         bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    yol = tur_yolu(graf, koordinat, DEPO, birey)
    plt.plot([koordinat[n][1] for n in yol], [koordinat[n][0] for n in yol],
             color="tab:red", linewidth=2, zorder=2, label=f"GA turu ({uzunluk} km)")
    for ad, (enlem, boylam) in koordinat.items():
        if ad == DEPO:
            renk = "black"
        elif ad in ADRESLER:
            renk = "tab:blue"
        else:
            renk = "white"
        plt.scatter(boylam, enlem, s=80, color=renk, edgecolor="black", zorder=3)
        plt.text(boylam + 0.0004, enlem + 0.0004, ad, fontsize=9, zorder=5,
                 bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75))
    for i, ad in enumerate(birey, start=1):     # teslim sırası numaraları
        enlem, boylam = koordinat[ad]
        plt.text(boylam - 0.0011, enlem - 0.0008, str(i), fontsize=10, color="tab:red", fontweight="bold", zorder=5)
    plt.xlabel("Boylam")
    plt.ylabel("Enlem")
    plt.title(f"Kadıköy teslimat haritası ve GA turu (seed = {OGRENCI_NO})")
    plt.scatter([], [], s=80, color="black", edgecolor="black", label="Depo")
    plt.scatter([], [], s=80, color="tab:blue", edgecolor="black", label="Teslimat adresi")
    plt.scatter([], [], s=80, color="white", edgecolor="black", label="Ara nokta")
    plt.legend(loc="lower left", fontsize=9)
    plt.tight_layout()
    plt.savefig("harita_tur.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    ornekshehir_testi()
    koordinat, graf, mesafe = kendi_haritam()
    grafikleri_ciz(koordinat, graf, mesafe)
