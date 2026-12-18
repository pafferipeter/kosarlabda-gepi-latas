"""
Kosárlabda-videó elemzése egyetlen fájlban: az első menet (pálya, játékosok, csapatszínek, mezszámok, labda),
a második menet (simítás, azonosítás) és a statisztika.

Használat: python vegso.py [--video videok/<videó>.mp4] [--keret0 ...] [--keret1 ...] [--start N] [--end N]
A keretet (a két csapat mezszámait) és a pálya típusát a beállítások elején kell megadni.
"""
import argparse
import cv2
import numpy as np
import os
import queue
import re
import sys
import threading
from collections import Counter, defaultdict, deque
from itertools import combinations
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter
from ultralytics import YOLO

# 1. Beállítások

# 1.1 Videó és csapatok

# alapértelmezett videó és keret: ha induláskor semmit nem adunk meg (Enter), ezek érvényesek. A keret0-ba MINDIG a
# világosabb mezű csapat számai kerülnek (a színfelismerés a világosabb csapatot nevezi T0-nak).
alap_video = os.path.join('videok', 'paolo_golpassz.mp4')
keret0 = ['3', '4', '34', '5', '23']          # paolo_golpassz.mp4
keret1 = ['0', '29', '9', '42', '10']

palya_tipus = 'nba'                 

# 1.2 Futtatás


# a futásmappák helye
# a játékos- és a pózmodell (YOLO11)
jatekos_modell_fajl = 'yolo11m-seg.pt'
poz_modell_fajl = 'yolo11m-pose.pt'

mappa = os.path.dirname(os.path.abspath(__file__))
for _m in (mappa, os.path.dirname(mappa), os.path.dirname(os.path.dirname(mappa))):
    if os.path.isfile(os.path.join(_m, jatekos_modell_fajl)):
        mappa = _m
        break

mappa_elotag = 'debug'          # a futásmappák neve: debug1, debug2, ...

# 1.3 Játékosdetektálás és követés

jatekos_meret = 1280            # a játékosdetektor bemeneti mérete (nagyobb: a távoli játékosok is elég nagyok)
jatekos_min_mag = 30            # ennél kisebb (px) dobozt eldobunk
jatekos_min_szel = 10

# a YOLO beépített követője párosítja a képkockák között a detekciókat
yolo_koveto = "botsort"         # kameramozgás-kompenzációval (a kamera pásztáz)
koveto_puffer_mp = 1.0          # ennyi másodpercig őrzi egy elveszett ember azonosítóját (a YOLO-követő is), és
                                # ennyi ideje eltűnt emberhez köthetünk vissza
yolo_alacsony_kuszob = 0.30     # a detektálás konfidencia-küszöbe; a BoT-SORT első párosítási köre és új követés is
                                # csak ennél erősebb detekcióból
yolo_gyenge_kuszob = 0.10       # a BoT-SORT második (ByteTrack) köre: a 0,10-0,30 közötti gyenge detekció csak egy
                                # meglévő követést folytathat (pl. takarásban), újat nem indít
yolo_parosit_kuszob = 0.90      # a képtérbeli párosítás küszöbe
koveto_fajl = os.path.join(mappa, 'tracker_basket.yaml')


# ha a YOLO új azonosítót ad valakinek, de pár képkockával korábban egy azóta eltűnt ember ott volt a közelben,
# a régi azonosító folytatódik (egy ember rövid idő alatt nem kerülhet messzire)
visszakot_kapu_cm = 150.0       # a visszakötés kapuja: az új detekció legfeljebb ennyire (pályán) az eltűnt utolsó helyétől

# a pályán kívüli detekciók: a talppont legfeljebb ennyire lehet a vonalakon túl (nézők, cserepad)
kint_oldal_cm = 50.0
kint_alapv_cm = 150.0           # az alapvonalnál többet engedünk (bedobás, lepattanó)
kint_oldal_biro_cm = 150.0      # a bíró gyakran 0,5-1 m-rel a vonalon kívül áll
kint_alapv_biro_cm = 200.0

# a kép alján levágott embernél a doboz alja nem a talppont: a póz lábpontjaiból keressük
levagott_szel_px = 4            # a doboz alja ennyi px-en belül van a kép aljához: levágott
lab_kp_konf = 0.35
# ha a doboz alja a kép alsó ennyi részében van, és a pózban nincs bokapont, a lábat a kép alja vagy az eredményjelző
# levágja: a talppont ilyenkor a csípő alatt függőlegesen a felsőtest hosszának (váll közepe - csípő közepe) ennyiszeresével
levagott_kep_also = 0.10
levagott_hossz_szor = 1.5

# 1.4 Szerepek (T0, T1, bíró)

szerep_ablak_mp = 0.5           # a szerep-szavazás ablaka (mp)

# szerep-hozzárendelés: aki egyik szerepben sem éri el az egys_min_pont-ot, kiesik; szerepenként 5 / 5 / 3 hely
egys_min_pont = 0.20            # a szereposztás küszöbe: ennél kisebb illeszkedéssel inkább kiesik (-ln költség)
egys_kvota = {0: 5, 1: 5, 'ref': 3}

# bírók: a vonalak közelében természetes, a pálya belsejében ritka; egy oldalon csak egy bíró áll
biro_mely_cm = 400.0
biro_vonal_sav_cm = 150.0
biro_zona_sarok_cm = 150.0      # a sarokban álló bíró mindkét zónába jó
biro_zona_buntetes = 0.0        # nem illő zónába nem kerülhet bíró
# a bíró hosszú sötét nadrágja
biro_nadrag_l_max = 85
biro_nadrag_c_max = 20.0        # a bírói nadrág színdússága legfeljebb ennyi (fekete anyag; a csarnok fénye
                                # színezheti, a sötétkék nadrág és a sötét bőr ennél színesebb)
biro_felso_y0, biro_felso_y1 = 0.60, 0.70
biro_also_y0, biro_also_y1 = 0.80, 0.92
biro_lab_egyforma_max = 30.0
biro_csapat_igeny_arany = 0.50
biro_szigoru_min_pixel = 100
biro_szigoru_min_arany = 0.30
levagott_biro_min_arany = 0.40  # levágott embernél (nem látszik a nadrág) a bírói felső színe ennyi arányban kell

# ülő emberek (cserepad, nézők, fotósok) a póz alapján; csak a pályán kívül nézzük
ul_sav_cm = 0.0
ul_kp_konf = 0.35               # a csípő- és térdpontok minimális konfidenciája
ul_comb_ul = 0.25               # a comb függőleges hossza / törzshossz e alatt: ül (és kiesik)
ul_arany_max = 1.4              # a pályán kívül: a doboz magassága / szélessége e alatt: ül (és kiesik)

# 1.5 Csapatszínek

szin_tur = 30.0
bor_also = np.array([0, 30, 60], dtype=np.uint8)       # bőrszín HSV-határai
bor_felso = np.array([25, 150, 255], dtype=np.uint8)

# automatikus csapatszín: az első auto_szin_mp másodperc pályán álló embereinek mezszínéből, nadrágjából, mezszámából
auto_szin_mp = 10.0
auto_szin_kocka = 50
auto_belso_oldal_cm = 200.0     # a belső sáv az oldalvonaltól ennyivel beljebb kezdődik ...
auto_belso_alap_cm = 100.0      # ... az alapvonaltól ennyivel
auto_belso_min = 20             # ennyi belső minta kell a csoportosításhoz
auto_belso_l_suly = 0.5         # a csoportosításnál a világosság súlya (a színezeté 1)
auto_biro_oldal_cm = 100.0      # bírójelölt: az oldalvonaltól befelé és kifelé legfeljebb ennyire ...
auto_biro_alap_cm = 200.0       # ... vagy az alapvonal mögött legfeljebb ennyire (a pályán belül az alapvonalnál nem)
auto_biro_min = 5               # ennyi bíróminta kell a bíró saját színéhez


# 1.6 Póz és mezzóna

poz_meret = 320                 # a póz-kivágások bemeneti mérete
poz_koteg = 4                   # a pózmodell egyszerre ennyi kivágást kap (a GPU-meghajtó a nagy köteget nem bírja)
poz_torzs_idx = [5, 6, 11, 12]  # COCO: bal/jobb váll, bal/jobb csípő
mez_poz_konf = 0.25
mez_poz_kp_konf = 0.50          # a törzspontok (váll, csípő) minimális konfidenciája (mezzóna és színminta)
# a számzóna pózból: a négy törzspont befoglaló téglalapja, oldalanként mez_poz_szel_x-szel szélesebb (háttal
# állva a mez a vállpontokon túl is tart; a körvonalon kívüli részt a maszk úgyis levágja), a vállvonaltól a
# csípővonalig, és ennek az alsó mez_szam_vag_lent része levágva (a csípő környékén nem kezdődik szám)
mez_poz_szel_x = 0.20
mez_szam_vag_lent = 0.20
# póz nélkül a mezzóna (mez_zona): a maszk magasságának mez_vag_fent .. (1 - mez_vag_lent) része, itt 20-50%;
# a mezszám-olvasáshoz ennek is az alsó mez_szam_vag_lent része levágva
mez_vag_fent = 0.20
mez_vag_lent = 0.50
maszk_ablak_szel = 24
mez_nez_elol = 0.55             # az arcpontok (orr, szemek) átlagos konfidenciája e fölött: látszik az arc, nem háttal áll
mez_vall_oldal = 0.25           # vállszélesség / törzsmagasság e alatt: oldalnézet (a szám torzul), nem olvasunk

# 1.7 Mezszám-olvasás

mez_minden_mp = 0.2             # játékosonként legalább ennyi idő (mp) két olvasás között
mez_ocr_ujra_mp = 0.05          # ha nem háttal áll / nem a meze látszik: ennyi idő (mp) múlva újra
mez_rossz_ujra_mp = 0.05        # rossz kocka (takarás, életlen): ennyi idő (mp) múlva újra

# keret-alapú olvasás: a keret minden számára kiszámolja, mennyire illik a képre
# felismerő: az EasyOCR (Jaided AI) english_g2 CRNN-felismerője, a CTC-kimenetével
mez_ocr_gpu = True              # CUDA nélkül az EasyOCR magától CPU-n fut
mez_keret_min_konf = 0.25       # ez alatti konfidenciánál "nincs szám"
mez_keret_illik_kitevo = 0.35   # a "mennyire hasonlít egyáltalán" tényező súlya a konfidenciában
ocr_jegy_mag_resz = 0.30        # a legmagasabb folt legalább a kép ennyied része

# a mezzóna binarizálása: a csapat alapszínét eltávolítjuk, a szám fekete marad fehér alapon
bin_alapszin_tur_min = 30.0     # ennyin belül biztosan a mez színe
bin_alapszin_tur_max = 80.0     # az automatikus küszöb felső korlátja
bin_min_mez_resz = 0.33         # ha a maszknak ennél kisebb része a csapat színe, nem a csapat meze látszik (bíró, másik csapat, kar)
bin_min_folt_resz = 0.01        # ennél kisebb folt zaj
bin_max_folt_resz = 0.35        # ennél nagyobb folt nem számjegy
bin_sulyok = np.array([1.0, 1.0, 1.0], dtype=np.float32)   # a binarizálás saját Lab-súlyai
bin_nev_nagy_resz = 0.25        # a név-szűrésnél "nagy folt": legalább ekkora, mint a legnagyobb folt
bin_korbe_gyuru = 0.05          # a számjegyet a mez veszi körül: a folt körüli sáv ...
bin_korbe_nyitas_max = 0.10     # ... legfeljebb ekkora része eshet a mezen kívülre
bin_munka_min = 120             # a kivágást előbb legalább ekkorára nagyítjuk (rövidebb oldal, px)
bin_munka_max_nagyit = 6.0

# 1.8 Pálya

palya_modell_fajl = 'palya_pose.pt'     # a saját tanítású pálya-kulcspont modell
palya_modell_meret = 640        # a kép erre a négyzetre nyújtva megy a modellre (így készült az adathalmaz is)
palya_kp_konf_min = 0.60
palya_kihagy = {6, 26}           # a gyűrű alatti padlópont: a modell rendszeresen 25-30 px-re mellé teszi (valószínűleg a
                                # levegőben lévő gyűrűt tanulta meg), ezért a homográfiához nem használjuk
ai_minden_mp = 0.5              # ennyi másodpercenként fut a pályamodell (köztük optikai folyam követi a kamerát)
# két modellfutás között optikai folyam viszi a pályát: csak a padlóról vett pontokból (a pálya kitágítva, a játékosok,
# a horizont fölötti rész és a kép alja nélkül), teljes homográfiával
folyam_padlo_tag_cm = 150.0     # a pálya ennyivel kitágítva számít padlónak
folyam_also_resz = 0.15         # a kép alsó ennyi része (eredményjelző, TV-grafika) kimarad
ai_ujra_mp = 0.1                # homográfia nélkül ennyi másodpercenként próbálkozunk újra
max_kor_mp = 3.0                # ennyi másodperc után eldobjuk a homográfiát, ha a modell nem frissítette (addig a folyam viszi)
palya_min_pontok = 5            # ennyi kulcspont kell egy új homográfiához, és ennyinek kell illeszkednie (4-re mindig
                                # hibátlanul illeszkedik, a többi ellenőriz)
ransac_kuszob = 5.0             # px: a pályamodell kulcspontjainak RANSAC-küszöbe
palya_min_terjedes_cm = 100.0   # csavarodás ellen: az illeszkedő pontok a pályán x- és y-irányban is legalább ennyire
                                # terjedjenek szét, és a fő egyenesüktől (amelyre a legtöbb esik) legalább
palya_min_kivul = 2             # ennyi pont legyen ennél messzebb

# 1.9 Labda és birtoklás

labda_halo_stilus = {
    "ball_in_basket": ((0, 255, 0), 2),
    "ball":           ((0, 165, 255), 2),
    "net":            ((255, 255, 0), 2),
}
labda_teljes_minden_mp = 0.33   # követés közben is ennyi másodpercenként a teljes képet nézzük
labda_teljes_konf = 0.20        # a teljes képes keresés küszöbe (új követés is ettől indulhat)
labda_max_hiany_mp = 0.5        # ennyi ideig (mp) észlelés nélkül a követés megszűnik
labda_sodrodas_vissza_mp = 0.2  # ennyi ideig (mp) tartó hiányig a becsült helyzet még érvényes
labda_keres_meret = 1280        # a teljes képes keresés bemeneti mérete
labda_roi_nativ_fel = 160       # a labda körüli kivágás fél oldala ...
labda_roi_nativ_meret = 320     # ... és a felbontása
labda_roi_konf_v4 = 0.25        # a kivágásban ennyi konfidencia kell
labda_hiany_teljes_mp = 0.5     # ennyi ideig (mp) tartó hiány után azonnal teljes képes keresés
labda_gyenge_konf = 0.40        # ha a követett labda ennél gyengébb ...
labda_gyenge_teljes_minden_mp = 0.5  # ... ennyi másodpercenként nézzük a teljes képet
labda_valt_szel = 0.25          # máshol ennyivel erősebb találatra átállunk
labda_szabad_konf = 0.60        # követés közben a kapun kívüli találatra csak ennél erősebbnél (és nem a hálóban) állunk át

# labdabirtoklás (első menet): kockánként a labdát érintő csapatjátékos (csukló, ha nincs: testkörvonal, legfeljebb
# birt_erint_r labdasugárnyira; több közül a legközelebbi); birtokló az lesz, aki legalább birt_megerosit_mp ideig
# folyamatosan érintő, és a birtokló elveszíti a labdát, ha birt_elveszit_mp ideig senki nem érinti
birt_erint_r = 2.0              # érintés: a labda legfeljebb ennyi labdasugárnyira a csuklótól (vagy a testkörvonaltól)
birt_megerosit_mp = 0.1         # ennyi ideig folyamatosan érintő: birtokló lesz (váltás is csak így)
birt_elveszit_mp = 0.1          # ennyi ideig senki nem érinti: nincs birtokló
birt_csuklo_konf = 0.30


# 1.10 A képkockában megadott hosszak átszámolása
# az első menet másodpercben megadott beállításai képkockában: a videó fps-éből 

elso_menet_kockaban = ('ai_minden', 'ai_ujra', 'mez_minden', 'mez_ocr_ujra', 'mez_rossz_ujra',
                       'koveto_puffer', 'szerep_ablak',
                       'max_kor', 'labda_teljes_minden', 'labda_max_hiany', 'labda_sodrodas_vissza',
                       'labda_hiany_teljes', 'labda_gyenge_teljes_minden')   # a <név>_mp értékek képkockában


def ido_beall(fps):
    g = globals()
    for nm in elso_menet_kockaban:
        g[nm] = max(1, int(round(g[nm + '_mp'] * fps)))


# 2. A futás közös állapota

class allapot:
    # a futás közben kialakuló közös állapot: a főprogram tölti ki, a többi rész innen olvassa
    fps = None                      # a videó képkocka-sebessége
    paletta = None                  # a csapatok (és a bíró) színpalettája
    lab_sulyok = np.array([1.0, 1.0, 1.0], dtype=np.float32)   # a Lab-távolság súlyai (a csapatszínekből számolva)

    koveto_arg = "bytetrack.yaml"   # a YOLO-követő beállításfájlja

    kocka = 0                       # az aktuális képkocka sorszáma

    olvaso = None                   # az EasyOCR olvasó (első használatkor töltődik be)


# 3. Segédeszközök







# a két csapat kerete: a beállításokból, vagy induláskor bekérve (keret_beall)
def keret_beall(k0, k1):
    global keret, keret_mind
    keret = {0: {str(x).strip() for x in k0 if str(x).strip()}, 1: {str(x).strip() for x in k1 if str(x).strip()}}
    keret_mind = keret[0] | keret[1]


keret_beall(keret0, keret1)


def keret_szerep(role):
    # az adott szerephez érvényes mezszámok halmaza (üres = nincs megkötés).
    if role in (0, 1):
        return keret[role]
    return keret_mind if (keret[0] and keret[1]) else set()


# 3.1 Színkonverzió és távolság
def lab_bgr(lab_color):
    lab_pixel = np.uint8([[np.clip(lab_color, 0, 255)]])
    bgr_pixel = cv2.cvtColor(lab_pixel, cv2.COLOR_Lab2BGR)
    return tuple(int(c) for c in bgr_pixel[0, 0])


def lab_tav(pixels, ref, weights=None):
    if weights is None:
        weights = allapot.lab_sulyok
    diff = (np.asarray(pixels, dtype=np.float32) - np.asarray(ref, dtype=np.float32)) * weights
    return np.linalg.norm(diff, axis=-1)


def lab_suly_szamol(palettes, chroma_sep_threshold=25.0, l_weight_chromatic=0.5):
    p0, p1 = palettes[0]['primary'], palettes[1]['primary']
    ab_sep = float(np.linalg.norm(p0[1:] - p1[1:]))
    l_w = l_weight_chromatic if ab_sep >= chroma_sep_threshold else 1.0
    return np.array([l_w, 1.0, 1.0], dtype=np.float32)


def vetit(hom, pts):
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ np.asarray(hom, np.float64).T
    z = q[:, 2]
    zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    return q[:, :2] / zs[:, None]
# 4. Modellek

# OpenVINO (Intel CPU / Iris Xe): ugyanazok a súlyok, gyorsabban (exportálás: python openvino_teszt.py);
# exportált mappa (<név>_openvino_model) nélkül a .pt fut
ov_eszkoz    = 'intel:gpu'      # 'intel:gpu' = Iris Xe (mérve: ~4x gyorsabb, 100% egyezés), 'intel:cpu' = processzor
ov_modellek    = set()


def yolo_betolt(pt, task):
    pt_path = os.path.join(mappa, pt)
    ov_path = os.path.join(mappa, os.path.splitext(pt)[0] + '_openvino_model')
    if os.path.isdir(ov_path):
        try:
            m = YOLO(ov_path, task=task)
            ov_modellek.add(id(m))
            return m
        except Exception as e:
            print(f"[FIGYELEM] {pt}: az OpenVINO-modell nem tölthető be ({e}), marad a PyTorch")
    return YOLO(pt_path)


def modell_kw(m):
    # A predict/track hívás extra paraméterei az adott modellhez (OpenVINO-nál az eszköz; a .pt teljes pontossággal fut).
    if (id(m) in ov_modellek):
        return {'device': ov_eszkoz}
    return {}


jatekos_modell = yolo_betolt(jatekos_modell_fajl, 'segment')
labda_modell = yolo_betolt('labda.pt', 'detect')
poz_modell = yolo_betolt(poz_modell_fajl, 'pose')


# 5. Pálya geometria

# pályaméretek (nba: 94 x 50 láb, fiba: 28 x 15 m), a gyűrű, a hárompontos ív, a festék és a büntetővonal
alapmeretek = {
    'nba': dict(hossz=2866.0, szel=1524.0, gyuru_x=160.0, harom_r=724.0, harom_old=91.0, harom_sarok_x=427.0,
                festek_fel=244.0, bunteto_x=580.0, kor_r=183.0, jel_x=853.0),
    'fiba': dict(hossz=2800.0, szel=1500.0, gyuru_x=157.5, harom_r=675.0, harom_old=90.0, harom_sarok_x=299.0,
                 festek_fel=245.0, bunteto_x=580.0, kor_r=180.0, jel_x=832.5),
}


def meretek(tipus):
    # a választott pálya összes mérete egy szótárban, a számolt méretekkel együtt
    tipus = (tipus or 'nba').lower()
    if tipus not in alapmeretek:
        raise ValueError(f"Ismeretlen pályatípus: {tipus!r} (lehet: {', '.join(alapmeretek)})")
    m = dict(alapmeretek[tipus])
    m['tipus'] = tipus
    m['fel'] = m['hossz'] / 2.0
    m['gyuru_y'] = m['szel'] / 2.0
    m['festek_y1'] = m['gyuru_y'] - m['festek_fel']
    m['festek_y2'] = m['gyuru_y'] + m['festek_fel']
    m['iv_csucs_x'] = m['gyuru_x'] + m['harom_r']
    # ahol a hárompontos ív és a sarokban futó egyenes találkozik, a gyűrűből nézve
    m['iv_szog'] = float(np.arctan2(m['gyuru_y'] - m['harom_old'], m['harom_sarok_x'] - m['gyuru_x']))
    return m


def kulcspontok(m):
    # a pályamodell 33 kulcspontjának helye; a 18-32. pont a jobb kosár pontja, ezeket itt a bal félpályára
    # hajtjuk (a pályakövető teszi át őket a jobb félpályára)
    s, sz, gy = m['harom_old'], m['szel'], m['gyuru_y']
    alap = {
        0: (0.0, 0.0), 1: (0.0, s), 2: (0.0, m['festek_y1']), 3: (0.0, m['festek_y2']), 4: (0.0, sz - s),
        5: (0.0, sz), 6: (m['gyuru_x'], gy), 7: (m['harom_sarok_x'], s), 8: (m['harom_sarok_x'], sz - s),
        9: (m['bunteto_x'], m['festek_y1']), 10: (m['bunteto_x'], gy), 11: (m['bunteto_x'], m['festek_y2']),
        12: (m['jel_x'], 0.0), 13: (m['iv_csucs_x'], gy), 14: (m['jel_x'], sz),
        15: (m['fel'], 0.0), 16: (m['fel'], gy), 17: (m['fel'], sz),
    }
    tukor = {18: 12, 19: 13, 20: 14, 21: 9, 22: 10, 23: 11, 24: 7, 25: 8, 26: 6,
             27: 0, 28: 1, 29: 2, 30: 3, 31: 4, 32: 5}
    pontok = dict(alap)
    for k, v in tukor.items():
        pontok[k] = alap[v]
    return pontok


def vonalak(m):
    # a teljes pálya vonalai rajzoláshoz, mindegyik (pontok, zárt-e, szín, vastagság) alakban
    h, sz, fel, gy = m['hossz'], m['szel'], m['fel'], m['gyuru_y']
    r, bx, y1, y2 = m['kor_r'], m['bunteto_x'], m['festek_y1'], m['festek_y2']
    s, sx, gx, hr = m['harom_old'], m['harom_sarok_x'], m['gyuru_x'], m['harom_r']
    zold, sarga, turkiz = (0, 255, 0), (0, 255, 255), (255, 255, 0)
    korbe = np.linspace(0, 2 * np.pi, 40)
    felkor = np.linspace(-np.pi / 2, np.pi / 2, 25)
    iv = np.linspace(-m['iv_szog'], m['iv_szog'], 40)
    jobb_gyuru = h - gx

    v = []
    # a pálya széle, a felezővonal és a középkör
    v.append(([[0, 0], [h, 0], [h, sz], [0, sz]], True, zold, 2))
    v.append(([[fel, 0], [fel, sz]], False, zold, 2))
    v.append(([[fel + r * np.cos(a), gy + r * np.sin(a)] for a in korbe], True, zold, 2))
    # bal oldal: festék, büntetőkör, hárompontos vonal
    v.append(([[0, y1], [bx, y1], [bx, y2], [0, y2]], True, sarga, 2))
    v.append(([[bx + r * np.cos(a), gy + r * np.sin(a)] for a in felkor], False, sarga, 2))
    v.append(([[0, s], [sx, s]] + [[gx + hr * np.cos(a), gy + hr * np.sin(a)] for a in iv]
              + [[sx, sz - s], [0, sz - s]], False, turkiz, 2))
    # jobb oldal ugyanez tükrözve
    v.append(([[h, y1], [h - bx, y1], [h - bx, y2], [h, y2]], True, sarga, 2))
    v.append(([[h - (bx + r * np.cos(a)), gy + r * np.sin(a)] for a in felkor], False, sarga, 2))
    v.append(([[h, s], [h - sx, s]] + [[jobb_gyuru - hr * np.cos(a), gy + hr * np.sin(a)] for a in iv]
              + [[h - sx, sz - s], [h, sz - s]], False, turkiz, 2))
    return v


# 6. Pályakövetés

def palya_beall(kind):
    global palya_tipus, geo, palya_hossz, palya_szel, palya_fel, gyuru_x, gyuru_y
    global harom_r, harom_sarok_y, harom_sarok_x, palya_vonalak
    palya_tipus = (kind or 'nba').lower()
    geo = meretek(palya_tipus)
    palya_hossz, palya_szel = geo['hossz'], geo['szel']
    palya_fel = geo['fel']
    gyuru_x, gyuru_y = geo['gyuru_x'], geo['gyuru_y']
    harom_r, harom_sarok_y, harom_sarok_x = geo['harom_r'], geo['harom_old'], geo['harom_sarok_x']
    palya_vonalak = vonalak(geo)


palya_beall(palya_tipus)
palya_pontok = kulcspontok(geo)





def palyan_kivul_cm(court_pos):
    # a talppont pályán kívülisége: (alapvonalon túl cm, oldalvonalon túl cm); (0, 0) = a pályán
    if court_pos is None:
        return 0.0, 0.0
    cx, cy = court_pos
    return max(0.0, -cx, cx - palya_hossz), max(0.0, -cy, cy - palya_szel)


def tilos_helyen(court_pos, ref=False):
    # igaz, ha a talppont a megengedett sávon kívül esik (bírónál szélesebb a sáv)
    dx, dy = palyan_kivul_cm(court_pos)
    if ref:
        return dx > kint_alapv_biro_cm or dy > kint_oldal_biro_cm
    return dx > kint_alapv_cm or dy > kint_oldal_cm


def palya_tav(court_pos):
    # kiszámolja a talppont legrövidebb távolságát a teljes pályától cm-ben.
    if court_pos is None:
        return 0.0
    cx, cy = court_pos
    dx = max(0.0, -cx, cx - palya_hossz)
    dy = max(0.0, -cy, cy - palya_szel)
    return float(np.hypot(dx, dy))


class Kp:
    __slots__ = ('x', 'y', 'confidence')

    def __init__(self, x, y, c):
        self.x, self.y, self.confidence = x, y, c


class Becsles:
    def __init__(self, kps):
        self.keypoints = kps


class Eredmeny:
    def __init__(self, preds):
        self.predictions = preds


class PalyaModell:
    # a saját pálya-kulcspontmodell (YOLO-pose, 33 pont), OpenVINO-val, ha van exportált változat

    def __init__(self, pt):
        self.model = yolo_betolt(pt, 'pose')

    def becsul(self, img):
        h, w = img.shape[:2]
        # az adathalmaz képei négyzetre nyújtva készültek, a modell torzított arányú képen tanult: futáskor is így
        # kell kapnia, különben a pontok elcsúsznak; a pontokat utána visszaskálázzuk
        inp = cv2.resize(img, (palya_modell_meret, palya_modell_meret), interpolation=cv2.INTER_AREA)
        r = self.model.predict(inp, imgsz=palya_modell_meret, verbose=False, **modell_kw(self.model))[0]
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return [Eredmeny([])]
        k = int(np.argmax(r.boxes.conf.cpu().numpy()))
        xy = r.keypoints.xy[k].cpu().numpy()
        xy = xy * np.array([w / float(palya_modell_meret), h / float(palya_modell_meret)])
        cf = r.keypoints.conf[k].cpu().numpy() if r.keypoints.conf is not None else np.ones(len(xy))
        kps = [Kp(float(x), float(y), float(c)) for (x, y), c in zip(xy, cf)]
        return [Eredmeny([Becsles(kps)])]


palya_pt = os.path.join(mappa, palya_modell_fajl)
if not os.path.isfile(palya_pt):
    sys.exit(f"Hiba: nincs meg a pályamodell: {palya_pt}")
try:
    palya_modell = PalyaModell(palya_modell_fajl)
except Exception as e:
    sys.exit(f"Hiba: a pályamodell nem tölthető be ({e})")

def teljes_xy(k):
    # egy kulcspont helye a teljes pályán: 0-14 a bal félpálya, 15-17 a felezővonal, 18-32 a jobb félpálya (a
    # palya_pontok ezeket az 1. félpályára hajtja, itt kihajtjuk).
    x, y = palya_pontok[k]
    return (palya_hossz - x, y) if k >= 18 else (x, y)


def kamera_elott(hom, right=None):
    # valódi kamera előtt a látott félpálya sarkainak homogén w-je egyforma előjelű; ha nem, a H lehetetlen.
    # right=None: mindkét félpályát nézzük.
    if hom is None or not np.all(np.isfinite(hom)):
        return False
    halves = [(palya_fel, palya_hossz)] if right else [(0.0, palya_fel)] if right is not None else \
        [(0.0, palya_fel), (palya_fel, palya_hossz)]
    for x0, x1 in halves:
        c_ = np.array([[x0, 0, 1], [x1, 0, 1], [x1, palya_szel, 1], [x0, palya_szel, 1]], float)
        w = c_ @ np.asarray(hom, float)[2]
        if not (np.all(w > 0) or np.all(w < 0)):
            return False
    return True


def egyenesen_kivul(p_, tol):
    # hány pont esik tol-nál messzebb a pontok fő egyenesétől (amelyik két pontjukon átmenő egyenesre a legtöbb esik)
    best = None
    for i, j in combinations(range(len(p_)), 2):
        d = p_[j] - p_[i]
        l_ = float(np.hypot(*d))
        if l_ < 1e-6:
            continue
        dist = np.abs((p_[:, 0] - p_[i, 0]) * d[1] - (p_[:, 1] - p_[i, 1]) * d[0]) / l_
        on = int(np.sum(dist <= tol))
        if best is None or on > best[0]:
            best = (on, int(np.sum(dist > tol)))
    return best[1] if best else 0


def robusztus_h(src, dst, thr=10.0):
    # RANSAC (OpenCV: véletlen négyesek, a végén Levenberg-Marquardt az illeszkedő pontokon), majd ellenőrzés: legalább
    # palya_min_pontok illeszkedő pont; ezek a pályán x- és y-irányban is legalább palya_min_terjedes_cm-re terjednek
    # szét, és legalább palya_min_kivul pont ennél messzebb van a fő egyenesüktől (különben a pálya a vonal körül
    # "megcsavarodhat"); a látott félpálya a kamera előtt legyen. Visszaad: (H, inlier-maszk) vagy (None, None).
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    if len(src) < 4:
        return None, None
    hom, mask = cv2.findHomography(src.astype(np.float32), dst.astype(np.float32), cv2.RANSAC, thr)
    if hom is None or mask is None or not np.all(np.isfinite(hom)) or abs(hom[2, 2]) < 1e-12:
        return None, None
    inl = mask.ravel().astype(bool)
    if inl.sum() < palya_min_pontok:
        return None, None
    p_in = src[inl]
    if np.ptp(p_in[:, 0]) < palya_min_terjedes_cm or np.ptp(p_in[:, 1]) < palya_min_terjedes_cm or \
            egyenesen_kivul(p_in, palya_min_terjedes_cm) < palya_min_kivul:
        return None, None
    right = bool(np.mean(src[:, 0]) > palya_fel)     # melyik félpálya pontjai
    if not kamera_elott(hom, right):
        return None, None
    return hom / hom[2, 2], inl


class PalyaKoveto:
    def __init__(self):
        self.hom = None
        self.hom_inv = None
        self.age = 0
        self.last_try = -10 ** 9
        self.prev_gray = None


    def _optikai_folyam(self, prev_g, curr_g, exclude_boxes=None):
        # csak a padló pontjai (a pálya + folyam_padlo_tag_cm), a játékosok és a kép alja nélkül; Shi-Tomasi sarkok,
        # Lucas-Kanade követés, a két kép közti homográfia RANSAC-kal (2 px, legalább 15 illeszkedő pont)
        h, w = prev_g.shape
        if self.hom is None or self.hom_inv is None:
            return
        lep = 8                                                 # durva rácson döntjük el, mi a padló
        ys, xs = np.mgrid[0:h:lep, 0:w:lep]
        pix = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)]).astype(np.float64)
        hinv = np.asarray(self.hom_inv, np.float64)
        c = hinv @ pix
        kozep = hinv @ np.array([w / 2.0, h * 0.75, 1.0])
        ok = np.sign(c[2]) == np.sign(kozep[2])                 # a horizonton túl nem padló
        with np.errstate(divide='ignore', invalid='ignore'):
            cx, cy = c[0] / c[2], c[1] / c[2]
        t = folyam_padlo_tag_cm
        ok &= (cx > -t) & (cx < palya_hossz + t) & (cy > -t) & (cy < palya_szel + t)
        mask = cv2.resize(ok.reshape(ys.shape).astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
        mask[int(h * (1.0 - folyam_also_resz)):, :] = 0
        for box in exclude_boxes or ():
            x1, y1, x2, y2 = map(int, box)
            mask[max(0, y1 - 15):min(h, y2 + 15), max(0, x1 - 15):min(w, x2 + 15)] = 0
        p0 = cv2.goodFeaturesToTrack(prev_g, maxCorners=300, qualityLevel=0.01, minDistance=10, mask=mask)
        # ha a folyam nem ad megbízható mozgást, ez a kocka nem frissül (a következő modellfutás helyreteszi)
        if p0 is None or len(p0) < 15:
            return
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_g, curr_g, p0, None, winSize=(21, 21), maxLevel=3)
        if p1 is None:
            return
        a, b = p0[st == 1], p1[st == 1]
        if len(a) < 15:
            return
        hm, inl = cv2.findHomography(a, b, cv2.RANSAC, 2.0)     # RANSAC: a rosszul követett pontok (villanás, elmosódás) ellen
        if hm is None or not np.all(np.isfinite(hm)) or inl is None or int(inl.sum()) < 15:
            return
        uj = hm @ np.asarray(self.hom, np.float64)
        uj = uj / uj[2, 2]
        try:
            self.hom_inv = np.linalg.inv(uj)
            self.hom = uj
        except np.linalg.LinAlgError:
            pass

    def update(self, frame, kocka, prev_boxes=None):
        self.age += 1                       # egy hívás = egy kocka
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.hom is not None and self.age > max_kor:
            self.hom = None
            self.hom_inv = None

        self._calls = getattr(self, '_calls', -1) + 1      # hívásszámláló (minden kocka egy hívás)
        due_ai = self._calls % ai_minden == 0
        if self.hom is None and kocka - self.last_try >= ai_ujra:
            due_ai = True

        if (self.hom is not None and self.prev_gray is not None):
            self._optikai_folyam(self.prev_gray, curr_gray, exclude_boxes=prev_boxes)
        if due_ai:
            self.last_try = kocka
            self._ai_becsles(frame)

        self.prev_gray = curr_gray

    @staticmethod
    def _pontok(result):
        points = []
        if hasattr(result, "predictions") and len(result.predictions) > 0:
            for idx, kp in enumerate(result.predictions[0].keypoints):
                if kp.confidence >= palya_kp_konf_min and idx in palya_pontok and idx not in palya_kihagy:
                    points.append((idx, float(kp.x), float(kp.y), float(kp.confidence)))
        return points

    def _ai_becsles(self, frame):
        # a pálya-kulcspontokat a modell által adott sorszámuk szerinti helyükre tesszük (teljes_xy: 0-14 bal
        # félpálya, 15-17 felezővonal, 18-32 jobb félpálya), és egy RANSAC-illesztés (robusztus_h) adja az új H-t.
        # Kevés pontnál nincs új H: a pályát addig az optikai folyam viszi.
        try:
            res = palya_modell.becsul(frame)[0]
        except Exception:
            return
        pts = self._pontok(res)
        if len(pts) < max(4, palya_min_pontok):     # 4 ponttal a RANSAC nem tud kiszűrni egy rossz pontot
            return
        src = np.float32([teljes_xy(p[0]) for p in pts])
        dst = np.float32([(p[1], p[2]) for p in pts])
        hom_uj, _ = robusztus_h(src, dst, ransac_kuszob)
        if hom_uj is None:
            return
        try:
            hom_inv_uj = np.linalg.inv(hom_uj)
        except np.linalg.LinAlgError:
            return
        self.hom = hom_uj
        self.hom_inv = hom_inv_uj
        self.age = 0


# 7. Egy ember kivágása: maszk, mezzóna, póz



class SzerepSzavazo:
    # szerep (0 / 1 / 'ref') szavazóablak egy trackhez: az utolsó szerep_ablak kocka szavazatai. A szerepet
    # a hozzárendelés (szerepek) adja a szavazatok arányából és a pályán elfoglalt helyből.

    def __init__(self):
        self.votes = deque(maxlen=szerep_ablak)

    def add(self, frame_role):
        if frame_role is not None:
            self.votes.append(frame_role)


# 7.1 Maszk, zónák, póz

class DobozMaszk:
    def __init__(self, mask_pts, x1, y1, x2, y2, frame_w, frame_h, margin=maszk_ablak_szel):
        self.shape = (frame_h, frame_w)
        self.x0 = max(0, x1 - margin)
        self.y0 = max(0, y1 - margin)
        self.x1 = min(frame_w, x2 + margin)
        self.y1 = min(frame_h, y2 + margin)
        self.data = np.zeros((max(0, self.y1 - self.y0), max(0, self.x1 - self.x0)), dtype=np.uint8)
        if self.data.size > 0:
            pts = mask_pts.astype(np.int32) - np.array([self.x0, self.y0], dtype=np.int32)
            cv2.fillPoly(self.data, [pts], 255)

    def kivag(self, ya, yb, xa, xb):
        out = np.zeros((max(0, yb - ya), max(0, xb - xa)), dtype=np.uint8)
        oy0, oy1 = max(ya, self.y0), min(yb, self.y1)
        ox0, ox1 = max(xa, self.x0), min(xb, self.x1)
        if oy1 > oy0 and ox1 > ox0:
            out[oy0 - ya:oy1 - ya, ox0 - xa:ox1 - xa] = \
                self.data[oy0 - self.y0:oy1 - self.y0, ox0 - self.x0:ox1 - self.x0]
        return out


def biro_nadrag(up, lo):
    # hosszú fekete (bírói) nadrág-e: a comb- és a lábszár-sáv (Lab) együtt sötét, egymáshoz hasonló és mindkettő
    # színtelen (a sötét bőr és a sötétlila / sötétkék nadrág színes). Visszatér: igen/nem
    l_lab = float((up[0] + lo[0]) / 2.0)
    c_up = float(np.hypot(up[1] - 128.0, up[2] - 128.0))
    c_lo = float(np.hypot(lo[1] - 128.0, lo[2] - 128.0))
    kul = float(lab_tav(up, lo))
    return bool(l_lab <= biro_nadrag_l_max and kul < biro_lab_egyforma_max
                and c_up <= biro_nadrag_c_max and c_lo <= biro_nadrag_c_max)


def sav_lab(lab_frame, person_mask, x1, x2, y_from, y_to, kernel, min_pixels=30):
    mag, szel = lab_frame.shape[:2]
    xa, xb = max(0, int(x1)), min(szel, int(x2))
    ya, yb = max(0, int(y_from)), min(mag, int(y_to))
    if yb <= ya or xb <= xa:
        return None
    m = cv2.erode(person_mask.kivag(ya, yb, xa, xb), kernel, iterations=2) == 255
    if np.count_nonzero(m) < min_pixels:
        return None
    return np.median(lab_frame[ya:yb, xa:xb][m], axis=0)


def mez_zona(person_mask, mask_pts, x1, x2, alul_vag=0.0):
    # póz nélküli zóna: a maszk magasságának mez_vag_fent .. (1 - mez_vag_lent) része, a doboz szélességében, a
    # maszkkal körülvágva; alul_vag: ennek a sávnak az alsó ekkora része levágva (a mezszámhoz)
    mag, szel = person_mask.shape[:2]
    my1, my2 = float(mask_pts[:, 1].min()), float(mask_pts[:, 1].max())
    mh = my2 - my1
    if mh < 1:
        return None
    y_from = my1 + mez_vag_fent * mh
    y_to = my1 + (1.0 - mez_vag_lent) * mh
    y_to = y_to - alul_vag * (y_to - y_from)

    ya, yb = max(0, int(y_from)), min(mag, int(y_to) + 1)
    xa, xb = max(0, x1), min(szel, x2)
    if yb <= ya or xb <= xa:
        return None

    eroded = np.array(person_mask.kivag(ya, yb, xa, xb), copy=True)
    rows = np.arange(ya, yb)
    eroded[(rows < y_from) | (rows > y_to), :] = 0

    pts = cv2.findNonZero(eroded)
    if pts is None:
        return None
    bx, by, bw_, bh_ = cv2.boundingRect(pts)
    return xa + bx, ya + by, eroded[by:by + bh_, bx:bx + bw_]


def poz_kivagas(frame, box):
    # A póz-modellnek szánt kivágás. Visszatérés: (crop, px1, py1) vagy None.
    mag, szel = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    pad_w, pad_h = int(bw * 0.05), int(bh * 0.05)
    px1, py1 = max(0, x1 - pad_w), max(0, y1 - pad_h)
    px2, py2 = min(szel, x2 + pad_w), min(mag, y2 + pad_h)
    crop = frame[py1:py2, px1:px2]
    if crop.shape[0] < 30 or crop.shape[1] < 15:
        return None
    return crop, px1, py1


def torzs_poz(res, px1, py1, crop_w, crop_h, box):
    # póz-eredményből törzs-téglalap (relatív), kulcspontok és hogy háttal áll-e. None, ha nincs jó póz.
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if res.keypoints is None or res.keypoints.conf is None or len(res.keypoints.xy) == 0:
        return None

    kxy = res.keypoints.xy.cpu().numpy()
    kcf = res.keypoints.conf.cpu().numpy()
    centers = res.boxes.xywh.cpu().numpy()[:, :2]
    idxs = poz_torzs_idx

    best, best_d = None, float('inf')
    for k in range(len(kxy)):
        if min(kcf[k][i] for i in idxs) <= mez_poz_kp_konf:
            continue
        d = float(np.hypot(centers[k][0] - crop_w / 2.0, centers[k][1] - crop_h / 2.0))
        if d < best_d:
            best, best_d = k, d
    if best is None:
        return None

    tx = [kxy[best][i][0] for i in idxs]
    ty = [kxy[best][i][1] for i in idxs]
    lx1, lx2 = max(0, int(min(tx))), min(crop_w, int(max(tx)))
    ly1, ly2 = max(0, int(min(ty))), min(crop_h, int(max(ty)))

    marg_x = int((lx2 - lx1) * mez_poz_szel_x)
    fx1, fx2 = max(0, lx1 - marg_x), min(crop_w, lx2 + marg_x)
    fy1, fy2 = ly1, ly2 - int((ly2 - ly1) * mez_szam_vag_lent)       # vállvonaltól, az alsó 20% nélkül
    if (fx2 - fx1) <= 15 or (fy2 - fy1) <= 15:
        return None

    rect = ((px1 + fx1 - x1) / float(bw), (py1 + fy1 - y1) / float(bh),
            (px1 + fx2 - x1) / float(bw), (py1 + fy2 - y1) / float(bh))

    face_conf = float(np.mean(kcf[best][0:3]))   # orr + két szem
    # háttal áll (csak ekkor olvasunk számot), ha mindhárom teljesül:
    #   - a vállak nincsenek egymás előtt (nem oldalnézet, ahol a szám torzul);
    #   - a váll-sorrend háttal állást mutat: COCO-ban az 5 = bal váll, háttal ez a kép bal oldalán van (sx < 0);
    #   - az arc nem látszik egyértelműen.
    sx = float(kxy[best][5][0] - kxy[best][6][0])
    torso_h = max(1.0, float(max(ty) - min(ty)))      # váll-csípő magasság: nem függ a tájolástól
    hattal = abs(sx) / torso_h >= mez_vall_oldal and sx < 0 and face_conf < mez_nez_elol
    return rect, hattal


def poz_zona(person_mask, rel, x1, y1, bw, bh):
    mag, szel = person_mask.shape[:2]
    ax1 = max(0, int(round(x1 + rel[0] * bw)))
    ay1 = max(0, int(round(y1 + rel[1] * bh)))
    ax2 = min(szel, int(round(x1 + rel[2] * bw)))
    ay2 = min(mag, int(round(y1 + rel[3] * bh)))
    if ax2 - ax1 < 15 or ay2 - ay1 < 15:
        return None

    zone_mask = person_mask.kivag(ay1, ay2, ax1, ax2)
    if cv2.countNonZero(zone_mask) < 0.25 * zone_mask.size:
        return None
    return ax1, ay1, zone_mask


poz_tar = {}     # yolo_id -> (rel (17x2) a dobozhoz mérve, konfidencia (17,)): az aktuális képkocka pózai
poz_nyers = {}   # yolo_id -> (eredmény, px1, py1, cw, ch, doboz): a pózmodell nyers kimenete (törzszóna)


def friss_poz(yid):
    # az aktuális képkocka póza (rel, conf) ehhez a yolo_id-hoz; None, ha nincs
    return poz_tar.get(yid) if yid is not None else None


def lab_pontok(box, yid, poz=None):
    # csípő/térd/boka pontok (11-16) képkoordinátában {index: (x, y)} a pózból (poz, vagy az aktuális képkockáé:
    # ugyanaz a yolo_id); póz nélkül üres
    poz = poz if poz is not None else friss_poz(yid)
    if poz is None:
        return {}
    rel, conf = poz
    x1, y1, x2, y2 = box
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    return {i: (x1 + rel[i][0] * bw, y1 + rel[i][1] * bh) for i in range(11, 17) if conf[i] >= lab_kp_konf}


def poz_sav(x1, y1, x2, y2, bw, bh, w, h, poz):
    # a csapatszín-minta területe biztos pózból: a négy törzspontra (bal váll, jobb váll, jobb csípő, bal csípő)
    # rajzolt négyszög (a nadrág nem kerül bele). Visszatér: (tx1, tx2, ty1, ty2, negyszog) - a négyszöget befoglaló
    # téglalap és benne a négyszög maszkja (uint8, 255 = benne); None, ha nincs biztos póz vagy a terület túl kicsi
    if poz is None:
        return None
    rel, conf = poz
    if min(float(conf[i]) for i in poz_torzs_idx) < mez_poz_kp_konf:
        return None
    pts = np.array([[x1 + float(rel[i][0]) * bw, y1 + float(rel[i][1]) * bh] for i in (5, 6, 12, 11)], np.float32)
    tx1, tx2 = max(0, int(max(x1, pts[:, 0].min()))), min(w, int(np.ceil(min(x2, pts[:, 0].max()))))
    ty1, ty2 = max(0, int(max(y1, pts[:, 1].min()))), min(h, int(np.ceil(min(y2, pts[:, 1].max()))))
    if tx2 - tx1 < max(6, 0.15 * bw) or ty2 - ty1 < max(8, 0.20 * bh):
        return None
    negyszog = np.zeros((ty2 - ty1, tx2 - tx1), np.uint8)
    hull = cv2.convexHull(np.round(pts - [tx1, ty1]).astype(np.int32))   # keresztbe álló pontoknál is négyszög
    cv2.fillConvexPoly(negyszog, hull, 255)
    return tx1, tx2, ty1, ty2, negyszog


def szin_sav(x1, y1, x2, y2, bw, bh, w, h, yid):
    # a csapatszín-minta területe: friss, biztos pózból a törzspontok négyszöge (poz_sav); különben a doboz 20-50%-a
    # (nagyjából a váll alatt a csípővonalig, a nadrág nélkül), oldalt 10-10% levágva, teljes téglalapként.
    # Visszatér: (tx1, tx2, ty1, ty2, terulet_maszk)
    sav = poz_sav(x1, y1, x2, y2, bw, bh, w, h, friss_poz(yid))
    if sav is not None:
        return sav
    tx1, tx2 = max(0, int(x1 + bw * 0.10)), min(w, int(x2 - bw * 0.10))
    ty1, ty2 = max(0, int(y1 + bh * 0.20)), min(h, int(y1 + bh * 0.50))
    return tx1, tx2, ty1, ty2, np.full((max(0, ty2 - ty1), max(0, tx2 - tx1)), 255, np.uint8)


def csipo_talp(box, yid, h):
    # (x, y) becsült talppont, ha a doboz alja a kép alsó levagott_kep_also részében van és nincs bokapont: a csípő
    # alatt a felsőtest hosszának levagott_hossz_szor-szorosával; különben None (a talppont a doboz aljának közepe)
    poz = friss_poz(yid)
    if poz is None:
        return None
    rel, conf = poz
    x1, y1, x2, y2 = box
    if y2 < (1.0 - levagott_kep_also) * h or conf[15] >= lab_kp_konf or conf[16] >= lab_kp_konf:
        return None
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    csipo = [(x1 + rel[i][0] * bw, y1 + rel[i][1] * bh) for i in (11, 12) if conf[i] >= lab_kp_konf]
    vall = [(x1 + rel[i][0] * bw, y1 + rel[i][1] * bh) for i in (5, 6) if conf[i] >= lab_kp_konf]
    if not csipo or not vall:
        return None
    cx, cy = (float(np.mean([p[k] for p in csipo])) for k in (0, 1))
    vx, vy = (float(np.mean([p[k] for p in vall])) for k in (0, 1))
    return cx, cy + levagott_hossz_szor * float(np.hypot(cx - vx, cy - vy))


def lab_szakasz(legs, a, b):
    # A két oldal (bal/jobb) közül az első, amelyiknél mindkét pont megvan: ((xa, ya), (xb, yb)) vagy None.
    for off in (0, 1):
        if a + off in legs and b + off in legs:
            return legs[a + off], legs[b + off]
    return None


def poz_futtat(crops):
    # a pózmodell a kivágásokon, poz_koteg méretű kötegekben (az eredmények sorrendje a kivágásoké)
    out = []
    for k in range(0, len(crops), poz_koteg):
        out += list(poz_modell.predict(crops[k:k + poz_koteg], conf=mez_poz_konf, imgsz=poz_meret, verbose=False,
                                       **modell_kw(poz_modell)))
    return out


def poz_becsles(frame, boxes, ids):
    # a pózmodell minden képkockán, minden emberre (egy kötegben), a detekció ELŐTT: a színminta, a nadrág, a
    # levágott talppont már ennek a kockának a pózából számol. Az eredmény a poz_tar / poz_nyers szótárba kerül
    # (yolo_id szerint, minden kockán újra)
    poz_tar.clear()
    poz_nyers.clear()
    owners, crops = [], []
    for box, yid in zip(boxes, ids):
        b = tuple(int(v) for v in box)
        pc = poz_kivagas(frame, b)
        if pc is not None:
            owners.append((int(yid), b, pc))
            crops.append(pc[0])
    if not crops:
        return
    results = poz_futtat(crops)
    for (yid, (x1, y1, x2, y2), (crop, px1, py1)), r in zip(owners, results):
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        ch, cw = crop.shape[:2]
        # teljes kulcspont-készlet (a kivágás közepén álló ember)
        if r.keypoints is None or r.keypoints.conf is None or len(r.keypoints.xy) == 0:
            continue
        kxy = r.keypoints.xy.cpu().numpy()
        kcf = r.keypoints.conf.cpu().numpy()
        ctr = r.boxes.xywh.cpu().numpy()[:, :2]
        k = int(np.argmin([np.hypot(q[0] - cw / 2.0, q[1] - ch / 2.0) for q in ctr]))
        kb, cb = kxy[k], kcf[k]
        rel = np.stack([(px1 + kb[:, 0] - x1) / bw, (py1 + kb[:, 1] - y1) / bh], axis=1)
        poz_tar[yid] = (rel, cb.copy())
        poz_nyers[yid] = (r, px1, py1, cw, ch, (x1, y1, x2, y2))


def kozos_poz(pairs, kocka):
    # a kocka pózaiból (poz_becsles) a játékosok állapota: teljes póz (csuklók), törzszóna és tájolás (mezszám)
    for tr, det in pairs:
        yid = getattr(tr, 'yolo_id', None)
        ny = poz_nyers.get(yid)
        tr.pose_full = poz_tar.get(yid)
        tr.pose_frame = kocka
        if ny is None:
            tr.hattal = False                          # régi tájolás ne ragadjon be
            continue
        r, px1, py1, cw, ch, box = ny

        # mezszám: törzs, tájolás
        parsed = torzs_poz(r, px1, py1, cw, ch, box)
        if parsed is None:
            tr.hattal = False
        else:
            trel, hattal = parsed
            tr.torso_rel = trel                        # mindig a legfrissebb póz (simítás nélkül)
            tr.hattal = hattal


def ules_pont(kxy, kcf):
    # ül-e: a comb függőleges hossza a törzshöz képest (állva ~1, ülve ~0) ul_comb_ul alatt; None, ha nincs jó pont
    vals = []
    for sh, hip, knee in ((5, 11, 13), (6, 12, 14)):
        if min(kcf[sh], kcf[hip], kcf[knee]) < ul_kp_konf:
            continue
        torso = abs(kxy[hip][1] - kxy[sh][1])
        if torso < 5:
            continue
        vals.append((kxy[knee][1] - kxy[hip][1]) / torso)
    if not vals:
        return None
    thigh = float(max(vals))                          # a jobban "álló" láb számít (egy felhúzott láb még nem ülés)
    return thigh < ul_comb_ul


def szelen(court_pos):
    if court_pos is None:
        return False
    cx, cy = court_pos
    depth = min(cx, palya_hossz - cx, cy, palya_szel - cy)   # negatív = kint
    return depth <= ul_sav_cm






# 8. Játékosok keresése

# 8.1 Játékosok detektálása (nyers, ID nélkül)

def koveto_beall():
    # a YOLO-követő beállításai (tracker_basket.yaml, minden induláskor újraírva)
    lines = [f"tracker_type: {yolo_koveto}",
             f"track_high_thresh: {yolo_alacsony_kuszob}",
             f"track_low_thresh: {yolo_gyenge_kuszob}",
             f"new_track_thresh: {yolo_alacsony_kuszob}",
             f"track_buffer: {koveto_puffer}",
             f"match_thresh: {yolo_parosit_kuszob}",
             "fuse_score: True"]
    lines += ["gmc_method: sparseOptFlow   # globális kameramozgás-kompenzáció",
              "proximity_thresh: 0.5",
              "appearance_thresh: 0.25",
              "with_reid: False"]
    try:
        with open(koveto_fajl, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines) + "\n")
        return koveto_fajl
    except OSError as e:
        print(f"[FIGYELEM] tracker_basket.yaml nem írható ({e}), bytetrack.yaml lesz használva")
        return "bytetrack.yaml"


def yolo_kovet(frame):
    # jatekos_modell.track hibatűréssel: ha az egyedi konfig nem megy, bytetrack.yaml. A kameramozgást a BoT-SORT
    # saját becslője (sparseOptFlow) kompenzálja; a pályából számolt mozgás a mérés szerint rontott (gmc_meres.py).
    try:
        return jatekos_modell.track(frame, classes=[0], conf=yolo_gyenge_kuszob, persist=True, imgsz=jatekos_meret,
                                    tracker=allapot.koveto_arg, verbose=False, **modell_kw(jatekos_modell))
    except Exception as e:
        if allapot.koveto_arg == "bytetrack.yaml":
            raise
        print(f"[FIGYELEM] A(z) {allapot.koveto_arg} nem működik ({e}); visszaesés: bytetrack.yaml")
        allapot.koveto_arg = "bytetrack.yaml"
        return jatekos_modell.track(frame, classes=[0], conf=yolo_gyenge_kuszob, persist=True, imgsz=jatekos_meret,
                                  tracker=allapot.koveto_arg, verbose=False, **modell_kw(jatekos_modell))


def detekcio(frame, lab_frame, team_palettes, palya_koveto, mask_pts, box, yid):
    # egy detekció feldolgozása (pálya-kapu, csapatszín, bíró). None, ha kiszűrjük.
    h, w = frame.shape[:2]
    erode_kernel = np.ones((3, 3), np.uint8)
    if len(mask_pts) < 3:
        return None
    x1, y1, x2, y2 = map(int, box)
    bw, bh = x2 - x1, y2 - y1

    if bh < jatekos_min_mag or bw < jatekos_min_szel:
        return None

    # a talppont: a doboz aljának közepe; ha a doboz alja a kép alsó 10%-ában van és nincs bokapont (a lábat a kép
    # alja vagy az eredményjelző levágja), a csípő alatt a felsőtest hosszának másfélszeresével
    truncated = y2 >= h - levagott_szel_px
    has_court = palya_koveto is not None and palya_koveto.hom_inv is not None
    legs = lab_pontok((x1, y1, x2, y2), yid)
    foot_y = float(y2)
    foot_x_pose = None
    cs = csipo_talp((x1, y1, x2, y2), yid, h)
    if cs is not None:
        foot_x_pose, foot_y = cs

    # 1. Pályakoordináta és távolság
    court_pos = None
    dist_cm = 0.0
    if has_court:
        foot_x = (x1 + x2) / 2.0 if foot_x_pose is None else foot_x_pose     # a doboz aljának közepe
        foot_pt = np.array([[foot_x, foot_y]], dtype=np.float32).reshape(-1, 1, 2)
        trans = cv2.perspectiveTransform(foot_pt, palya_koveto.hom_inv).reshape(-1, 2)
        if np.isfinite(trans[0][0]) and np.isfinite(trans[0][1]):
            court_pos = (float(trans[0][0]), float(trans[0][1]))
            dist_cm = palya_tav(court_pos)

    # Kemény kapuk: kizárólag pályán kívüliekre
    if dist_cm > 0.0:
        if tilos_helyen(court_pos, ref=True):   # a bírónak megengedett sávon is kívül: biztosan nem kell
            return None
        # a pályán kívül álló, a kép alján nem levágott ember, akinek a doboza ul_arany_max-szorosnál nem magasabb,
        # mint amilyen széles: ül (a közeli oldalon az ülők lábát takarja a szék, ott a pózból nem látszik)
        if not truncated and bh < ul_arany_max * bw:
            return None
    # a vonal mellett (a pályán belül vagy kívül) ülő ember a pózból (comb / törzs arány, ules_pont): kiesik
    if szelen(court_pos):
        poz = friss_poz(yid)
        if poz is not None and ules_pont(poz[0] * np.array([bw, bh]), poz[1]) is True:
            return None

    # 2. Maszk és törzs-színek
    person_mask = DobozMaszk(mask_pts, x1, y1, x2, y2, w, h)

    tx1, tx2, ty1, ty2, sav_maszk = szin_sav(x1, y1, x2, y2, bw, bh, w, h, yid)

    torso_bgr = frame[ty1:ty2, tx1:tx2]
    torso_lab = lab_frame[ty1:ty2, tx1:tx2]
    torso_poly_mask = cv2.bitwise_and(person_mask.kivag(ty1, ty2, tx1, tx2), sav_maszk)

    # a minta: a törzsnégyszög a játékos maszkjával (a háttér kiesik), a bőrszínű pixelek nélkül
    hsv_torso = cv2.cvtColor(torso_bgr, cv2.COLOR_BGR2HSV)
    skin_mask = cv2.inRange(hsv_torso, bor_also, bor_felso)

    final_torso_mask = cv2.bitwise_and(torso_poly_mask, cv2.bitwise_not(skin_mask))
    valid_pixels_lab = torso_lab[final_torso_mask == 255]

    assigned_label = None
    p0_count, p1_count = 0, 0
    p0_ratio, p1_ratio = 0.0, 0.0
    total_valid_pixels = len(valid_pixels_lab)

    if total_valid_pixels > 0:
        dists_p0 = lab_tav(valid_pixels_lab, team_palettes[0]['primary'])
        dists_p1 = lab_tav(valid_pixels_lab, team_palettes[1]['primary'])

        p0_count = int(np.sum(dists_p0 < szin_tur))
        p1_count = int(np.sum(dists_p1 < szin_tur))

        p0_ratio = p0_count / total_valid_pixels
        p1_ratio = p1_count / total_valid_pixels

        # a detekció abba a csapatba szavaz, amelynek alapszínéből több pixel van (egyenlőségnél nincs szavazat)
        if p0_count > p1_count:
            assigned_label = 0
        elif p1_count > p0_count:
            assigned_label = 1

    # 3. Bíró
    is_referee_frame = False
    # nadrág-sávok: póz-pontokból a comb és a lábszár közepe, különben dobozarányosan (levágott embernél nincs)
    thigh = lab_szakasz(legs, 11, 13) if legs else None
    shank = lab_szakasz(legs, 13, 15) if legs else None
    if thigh is not None or shank is not None:
        upper_lab = lower_lab = None
        if thigh is not None:
            (_, ay), (_, by_) = thigh
            upper_lab = sav_lab(lab_frame, person_mask, x1, x2,
                                        ay + 0.25 * (by_ - ay), ay + 0.75 * (by_ - ay), erode_kernel, min_pixels=15)
        if shank is not None:
            (_, ay), (_, by_) = shank
            lower_lab = sav_lab(lab_frame, person_mask, x1, x2,
                                        ay + 0.25 * (by_ - ay), ay + 0.75 * (by_ - ay), erode_kernel, min_pixels=15)
    elif truncated:
        upper_lab = lower_lab = None
    else:
        upper_lab = sav_lab(lab_frame, person_mask, x1, x2,
                                    y1 + bh * biro_felso_y0, y1 + bh * biro_felso_y1, erode_kernel)
        lower_lab = sav_lab(lab_frame, person_mask, x1, x2,
                                    y1 + bh * biro_also_y0, y1 + bh * biro_also_y1, erode_kernel)

    has_ref_pants = False
    if upper_lab is not None and lower_lab is not None:
        has_ref_pants = biro_nadrag(upper_lab, lower_lab)

    if total_valid_pixels > 0:
        dists_ref_p = lab_tav(valid_pixels_lab, team_palettes['ref']['primary'])
        ref_primary_count = int(np.sum(dists_ref_p < szin_tur))
        ref_ratio = ref_primary_count / float(total_valid_pixels)

        if has_ref_pants and p0_ratio < biro_csapat_igeny_arany and p1_ratio < biro_csapat_igeny_arany:
            is_referee_frame = True
        elif has_ref_pants and ref_primary_count >= biro_szigoru_min_pixel and ref_ratio >= biro_szigoru_min_arany:
            is_referee_frame = True
        elif (truncated and lower_lab is None and ref_ratio >= levagott_biro_min_arany
              and p0_ratio < biro_csapat_igeny_arany and p1_ratio < biro_csapat_igeny_arany):
            # a lába nem látszik: csak a bírói felső színe alapján (szigorúbb aránnyal)
            is_referee_frame = True

    frame_role = 'ref' if is_referee_frame else assigned_label

    # A játékosoknál szigorúbb a pályán kívüli sáv (oldalvonal 0,5 m, alapvonal 1,5 m); a bíró kintebb is állhat
    if frame_role != 'ref' and court_pos is not None and tilos_helyen(court_pos):
        return None

    # 4. A szerep biztossága (a csapatszavazás színellenőrzéséhez)
    if frame_role == 0:
        p_role = float(np.clip(p0_ratio / 0.45, 0.20, 1.0))
    elif frame_role == 1:
        p_role = float(np.clip(p1_ratio / 0.45, 0.20, 1.0))
    elif frame_role == 'ref':
        p_role = 0.95 if has_ref_pants else 0.70
    else:
        p_role = 0.25

    return {
        'yolo_id': int(yid),
        'box': (x1, y1, x2, y2),
        'p_role': p_role,
        'team': frame_role,
        'dist_cm': dist_cm,
        'contour': mask_pts.astype(np.int32),
        'mask': person_mask,
        'court_pos': court_pos,
        'bw': bw,
        'bh': bh,
        'id': None,

    }




def jatekosok(frame, lab_frame, team_palettes, palya_koveto=None):
    # szegmentáló modell a YOLO beépített követőjével (.track): minden detekció kap egy yolo_id-t.
    results = yolo_kovet(frame)
    candidates = []
    poz_tar.clear()                                    # az előző kocka pózai ne maradjanak meg
    poz_nyers.clear()
    r0 = results[0]
    if not (r0.masks is None or r0.boxes is None or len(r0.boxes) == 0 or r0.boxes.id is None):
        ids = r0.boxes.id.cpu().numpy().astype(int)
        boxes = r0.boxes.xyxy.cpu().numpy()
        polys = list(r0.masks.xy)
        poz_becsles(frame, boxes, ids)                 # póz mindenkinek, a detekció előtt (színminta, nadrág)
        for mask_pts, box, yid in zip(polys, boxes, ids):
            cand = detekcio(frame, lab_frame, team_palettes, palya_koveto, mask_pts, box, yid)
            if cand is not None:
                candidates.append(cand)

    return candidates


# 9. Mezszám-olvasás

# 9.1 Mezszám-felismerés


def ocr_olvaso():
    # az EasyOCR egyszer töltődik be (az első olvasáskor); szövegdetektort (CRAFT) nem használunk, csak a felismerőjét
    if allapot.olvaso is None:
        try:
            import easyocr
        except Exception as e:
            sys.exit(f"Hiba: az EasyOCR nem tölthető be ({e}); telepítsd: pip install easyocr")
        # a felismerő modellje (english_g2.pth) a program mappájában, az easyocr_modell mappában van (internet
        # nélkül tölt); a szövegdetektort (CRAFT) be sem töltjük
        hely = os.path.join(mappa, 'easyocr_modell')
        if not os.path.isfile(os.path.join(hely, 'english_g2.pth')):
            sys.exit(f"Hiba: nincs meg az EasyOCR modellje: {os.path.join(hely, 'english_g2.pth')}")
        allapot.olvaso = easyocr.Reader(['en'], gpu=mez_ocr_gpu, detector=False, verbose=False,
                                        model_storage_directory=hely, download_enabled=False)
    return allapot.olvaso


def felismero_valoszin(line):
    # a kivágott szám-sor oszloponkénti valószínűségei (CTC): (T, 11) tömb, 0. oszlop az üres jel, utána a 0-9 számjegyek
    import torch
    beolvaso = ocr_olvaso()
    kep_m = int(getattr(beolvaso, 'imgH', 64) or 64)          # a felismerő bemeneti magassága (64 px)
    h, w = line.shape[:2]
    rw = max(kep_m // 2, int(np.ceil(kep_m * w / float(h))))
    img = cv2.resize(line, (rw, kep_m), interpolation=cv2.INTER_CUBIC)
    kep_sz = max(kep_m, int(np.ceil(rw / float(kep_m))) * kep_m)
    if kep_sz > rw:                                           # jobb oldali kitöltés az utolsó oszloppal (mint az EasyOCR)
        img = np.hstack([img, np.repeat(img[:, -1:], kep_sz - rw, axis=1)])
    t = torch.from_numpy(img.astype(np.float32) / 255.0)
    t = ((t - 0.5) / 0.5).reshape(1, 1, kep_m, kep_sz).to(beolvaso.device)   # [-1, 1] közé, mint az EasyOCR
    text_for_pred = torch.zeros(1, int(kep_sz / 10) + 1, dtype=torch.long, device=beolvaso.device)
    with torch.no_grad():
        preds = beolvaso.recognizer(t, text_for_pred)
        prob = torch.softmax(preds.float(), dim=2)[0].cpu().numpy()          # (T, osztályok), 0. az üres jel
    cols = [0] + [beolvaso.converter.dict[d] for d in '0123456789']
    p = prob[:, cols]
    return p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)


def otsu(vals):
    vals = np.clip(vals, 0, 255).astype(np.uint8).reshape(-1, 1)
    if vals.size < 30:
        return None
    t, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t)


def mez_bin(raw, zmask, primary_lab):
    # a törzszónából eltávolítja a csapat alapszínét: a szám fekete, minden más fehér. None, ha nem a csapat meze
    # látszik (ha a tisztítás után nem marad szám-jelölt, a szám-sor keresése adja fel).
    h, w = raw.shape[:2]
    if h < 12 or w < 8:
        return None
    # a kis kivágást előbb nagyítjuk (nagyítás nélkül egyetlen olvasat sem lesz, l. ablációs mérés)
    ws = min(max(1.0, bin_munka_min / float(min(h, w))), bin_munka_max_nagyit)
    if ws > 1.0:
        raw = cv2.resize(raw, None, fx=ws, fy=ws, interpolation=cv2.INTER_CUBIC)
        zmask = cv2.resize(zmask, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_NEAREST)
        h, w = raw.shape[:2]
    lab = cv2.cvtColor(raw, cv2.COLOR_BGR2Lab).astype(np.float32)
    d = lab_tav(lab.reshape(-1, 3), primary_lab, bin_sulyok).reshape(h, w)
    # a maszkot csak a zmask adja (a sötét pixeleket nem zárjuk ki: a fehér mezen a fekete szám magja is sötét)
    valid = (zmask > 0)
    n_valid = int(np.count_nonzero(valid))
    if n_valid < 80:
        return None

    # 1. mez-pixelek: az alapszínhez közeliek. A küszöb képenként automatikus (Otsu a távolságokon),
    # így a mez árnyékos/fényes részei is "mez" maradnak, a szám viszont nem.
    t = otsu(d[valid])
    tol = float(np.clip(t if t is not None else bin_alapszin_tur_min, bin_alapszin_tur_min, bin_alapszin_tur_max))
    jersey = valid & (d < tol)
    if np.count_nonzero(jersey) < bin_min_mez_resz * n_valid:
        return None

    # 2. a mez területe: a mez-pixeleket összezárjuk és a körvonalukat kitöltjük -> a szám a mez "lyukaiban" ül.
    # Konvex burok nélkül: ami a mez körvonalán kívül van (a beloló kar, a zóna szélén a háttér), az nem lehet szám.
    k = max(3, int(round(min(h, w) / 6.0)) | 1)
    closed = cv2.morphologyEx(jersey.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    region = np.zeros((h, w), np.uint8)
    cv2.drawContours(region, cnts, -1, 255, -1)          # a külső körvonalak kitöltése (a belső lyukak is mezterület)
    if not np.any(region):
        return None

    # 3. a szám: a mez területén belüli, nem alapszínű pixelek
    number = valid & (region > 0) & ~jersey

    # 4. tisztítás (gyűrűteszt, méret, név)
    o = szam_tisztit(number.astype(np.uint8) * 255, h, w, valid & (region > 0))
    return o


def szam_tisztit(number, h, w, inside=None):
    # a szám-maszk tisztítása -> bináris kép (a szám fekete). A foltokon sorban:
    # 1. gyűrűteszt: a mezszámot minden oldalról a mez veszi körül, ezért ha egy folt körüli sáv jelentős része a
    #    mezen kívül esik, az mezszegély, kar széle vagy háttér;
    # 2. méret: a túl kicsi (zaj) és a túl nagy (árnyék, kar) foltok kiesnek;
    # 3. név: ha két nagy folt (legalább bin_nev_nagy_resz-szer akkora, mint a legnagyobb) egyértelműen egymás
    #    fölött van - a felső súlypontja az alsó teteje fölött van, vízszintesen átfednek, és a felső legalább olyan
    #    széles -, a felső a név, kiesik.
    number = (number > 0).astype(np.uint8)
    n, lab_cc, st, _ = cv2.connectedComponentsWithStats(number, connectivity=8)
    if inside is not None:
        r = int(round(bin_korbe_gyuru * min(h, w)))          # a nagyított képen legalább 2 px (min. 8 px x 6)
        ker_r = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        for i in range(1, n):
            x, y, ww, hh = st[i][:4]
            xa, ya, xb, yb = max(0, x - r), max(0, y - r), min(w, x + ww + r), min(h, y + hh + r)
            comp = lab_cc[ya:yb, xa:xb] == i
            ring = (cv2.dilate(comp.astype(np.uint8), ker_r) > 0) & ~comp
            tot = np.count_nonzero(ring)
            if tot and np.count_nonzero(ring & ~inside[ya:yb, xa:xb]) > bin_korbe_nyitas_max * tot:
                number[lab_cc == i] = 0
    n, lab_cc, st, cent = cv2.connectedComponentsWithStats(number, connectivity=8)
    marad = [i for i in range(1, n) if bin_min_folt_resz * h * w <= st[i][cv2.CC_STAT_AREA] <= bin_max_folt_resz * h * w]
    if len(marad) >= 2:
        amax = max(st[i][cv2.CC_STAT_AREA] for i in marad)
        nagy = [i for i in marad if st[i][cv2.CC_STAT_AREA] >= bin_nev_nagy_resz * amax]
        nev = set()
        for a in nagy:
            xa, ya, wa, _ = st[a][:4]
            for b in nagy:
                if a == b:
                    continue
                xb, yb, wb, _ = st[b][:4]
                fole = cent[a][1] <= yb and ya < yb
                atfed = min(xa + wa, xb + wb) - max(xa, xb) >= 0.3 * min(wa, wb)
                if fole and atfed and wa >= wb:
                    nev.add(a)
                    break
        marad = [i for i in marad if i not in nev]
    out = np.full((h, w), 255, np.uint8)
    out[np.isin(lab_cc, marad)] = 0
    return out


def ctc_logp(logp, label):
    # CTC: annak a log-valószínűsége, hogy a modell kimenete (logp: T x C, 0 = üres jel) pontosan a 'label'
    # szöveg (az összes igazítást összegezve)
    t_ = logp.shape[0]
    ext = [0]
    for c in label:
        ext += [c, 0]
    s_ = len(ext)
    ext = np.array(ext)
    skip_ok = np.zeros(s_, bool)
    for k in range(2, s_):
        skip_ok[k] = ext[k] != 0 and ext[k] != ext[k - 2]
    alpha = np.full(s_, -np.inf)
    alpha[0] = logp[0, 0]
    if s_ > 1:
        alpha[1] = logp[0, ext[1]]
    for t in range(1, t_):
        prev = alpha
        a = prev.copy()
        a[1:] = np.logaddexp(a[1:], prev[:-1])
        a[2:] = np.where(skip_ok[2:], np.logaddexp(a[2:], prev[:-2]), a[2:])
        alpha = a + logp[t, ext]
    return float(np.logaddexp(alpha[-1], alpha[-2]) if s_ > 1 else alpha[-1])


def szamsor_kivag(binary):
    # A bináris képből a szám sorának kivágása: a legmagasabb folt és a vele egy sorban lévő, hasonló
    # magasságú foltok (a fölötte lévő név, a kósza foltok kimaradnak). Visszatér: szürke kép vagy None.
    h = binary.shape[0]
    ink = (binary < 128).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    comps = [st[i] for i in range(1, n)]                 # (a kis foltokat a szam_tisztit már kiszűrte)
    if not comps:
        return None
    tall = max(comps, key=lambda c: c[3])
    if tall[3] < ocr_jegy_mag_resz * h:
        return None
    ty1, ty2 = tall[1], tall[1] + tall[3]
    keep = []
    for c in comps:
        ov = min(ty2, c[1] + c[3]) - max(ty1, c[1])
        if c[3] >= 0.4 * tall[3] and ov >= 0.5 * min(c[3], tall[3]):
            keep.append(c)
    x1 = min(c[0] for c in keep)
    x2 = max(c[0] + c[2] for c in keep)
    y1 = min(c[1] for c in keep)
    y2 = max(c[1] + c[3] for c in keep)
    return binary[y1:y2, x1:x2]


ocr_figy = {}


def ocr_keret(binary, roster):
    # keret-alapú olvasás: az EasyOCR felismerő oszloponkénti valószínűségeiből (CTC) a keret minden
    # számára kiszámoljuk, mennyire illik a képre. konf = (részesedés a keret-számok közt) x (illeszkedés ^ mez_keret_illik_kitevo),
    # illeszkedés = a legjobb keret-szám a szabad olvasathoz képest. Visszatér: (szám, konf) vagy None
    if not roster:
        return None
    line = szamsor_kivag(binary)
    if line is None:
        return None
    digits = '0123456789'
    p = felismero_valoszin(line)
    logp = np.log(np.clip(p, 1e-12, None))

    # szabad (megkötés nélküli) legjobb olvasat, összehasonlításnak
    best_path = p.argmax(axis=1)
    free, last = [], 0
    for k in best_path:
        if k != 0 and k != last:
            free.append(int(k))
        last = k
    lp_free = ctc_logp(logp, free) if free else float(np.sum(logp[:, 0]))

    nums = sorted(roster)
    lps = np.array([ctc_logp(logp, [digits.index(c) + 1 for c in n]) for n in nums])
    post = np.exp(lps - lps.max())
    post /= post.sum()
    bi = int(np.argmax(lps))
    best = nums[bi]
    fit = float(np.exp(min(0.0, lps[bi] - lp_free) / max(1, len(best))))
    conf = float(post[bi] * fit ** mez_keret_illik_kitevo)
    if conf < mez_keret_min_konf:
        return None
    return best, conf


def mezszam_lepes(frame, pairs, kocka):
    # pairs: [(track, detekció)] az aktuális képkockából. Póz (batch) -> törzszóna -> minőség -> számmodell
    # (batch), a nyers olvasatok a track naplójába (recent_reads) kerülnek; a számról a második menet dönt.

    targets = []
    for tr, det in pairs:
        if tr.role not in (0, 1) or det['dist_cm'] > 30.0:
            continue
        every = mez_minden
        if tr.last_attempt is None:
            tr.last_attempt = kocka - every + (tr.id % every)
        due = (kocka - tr.last_attempt) >= every
        targets.append((tr, det, every, due))

    # (a póz a detekció előtti póz-lépésből jön: poz_becsles, kozos_poz)

    # Zónák és minőség
    ocr_results = []
    for tr, det, every, due in targets:
        x1, y1, x2, _ = det['box']
        bw, bh = det['bw'], det['bh']
        person_mask = det['mask']

        zone = None
        if tr.torso_rel is not None:
            zone = poz_zona(person_mask, tr.torso_rel, x1, y1, bw, bh)
        if zone is None:
            zone = mez_zona(person_mask, det['contour'], x1, x2, mez_szam_vag_lent)
        if zone is None:
            if due:
                tr.last_attempt = kocka - every + max(0, every - mez_rossz_ujra)
            continue

        zx, zy, zmask = zone
        if not due:
            continue

        zh, zw = zmask.shape[:2]
        raw = frame[zy:zy + zh, zx:zx + zw]
        if raw.shape[:2] != zmask.shape[:2]:
            tr.last_attempt = kocka - every + max(0, every - mez_rossz_ujra)
            continue

        # olvasás: csak háttal álló játékosnál, a csapat alapszínét eltávolítva
        if not tr.hattal:
            tr.last_attempt = kocka - every + max(0, every - mez_ocr_ujra)   # nem háttal áll: pár kocka múlva újra nézzük
            continue
        tr.last_attempt = kocka
        palettes = allapot.paletta
        if not palettes or tr.role not in palettes:
            continue
        binary = mez_bin(raw, zmask, palettes[tr.role]['primary'])
        if binary is None:
            tr.last_attempt = kocka - every + max(0, every - mez_ocr_ujra)   # nem a csapat meze látszik (takarás): hamar újra
            continue
        r = None
        roster = keret_szerep(tr.role)
        if roster:
            try:
                r = ocr_keret(binary, roster)        # (szám, konf) vagy None
            except Exception as e:
                if not ocr_figy.get('roster'):
                    print(f"[FIGYELEM] Keret-alapú olvasás nem megy ({e}); ezen a kivágáson nincs olvasat.")
                    ocr_figy['roster'] = True
                r = None
        ocr_results.append((tr, r))

    for tr, r1 in ocr_results:
        if r1:
            # a nyers olvasat (szám, konfidencia) a naplóba kerül: a számról a második menet dönt
            tr.recent_reads.append((tr.last_frame, r1[0], r1[1]))


# 10. Csapatszínek

def fo_szin(lab_px):
    # egy ember mezzónájának fő színe (Lab): a bőr nélküli pixelek két csoportja közül a nagyobb középe.
    px = lab_px.astype(np.float32)
    if len(px) < 40:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _, lb, cc = cv2.kmeans(px, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    cnt = np.bincount(lb.ravel(), minlength=2)
    o = np.argsort(-cnt)
    return cc[o[0]]


def auto_szinek(cap, start_idx=0):
    # automatikus csapatszín: az első auto_szin_mp másodperc auto_szin_kocka kockájából a pályán állók mezszíne,
    # nadrágja (hosszú fekete = bírói) és ülése. A mezszín, a nadrág és az ülés ugyanúgy, mint a futásban:
    # pózból (a törzspontok négyszöge, a comb és a lábszár, a comb/törzs arány), póz nélkül a maszkból (mez_zona)
    # és dobozarányosan. A csoportosítás és a besorolás: belso_csoportok.
    # Visszatér: a paletták, vagy None.
    fps_v = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 10 ** 9
    a = max(0, int(start_idx))
    b = min(total - 1, a + int(auto_szin_mp * fps_v))
    want = sorted(set(np.linspace(a, b, auto_szin_kocka).astype(int).tolist()))
    kern = np.ones((3, 3), np.uint8)
    samples = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    pos = a
    for fi in want:
        while pos < fi:
            cap.grab()
            pos += 1
        ok, frame = cap.read()
        pos += 1
        if not ok:
            continue
        ct = PalyaKoveto()
        ct._ai_becsles(frame)
        hom_inv = ct.hom_inv
        res = jatekos_modell.predict(frame, classes=[0], conf=yolo_alacsony_kuszob, imgsz=jatekos_meret, verbose=False,
                                     **modell_kw(jatekos_modell))[0]
        if res.masks is None or res.boxes is None:
            continue
        lab_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2Lab)
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, w = frame.shape[:2]
        emb = []
        for mp, bb in zip(res.masks.xy, res.boxes.xyxy.cpu().numpy()):
            x1, y1, x2, y2 = map(int, bb)
            if len(mp) >= 3 and y2 - y1 >= jatekos_min_mag and x2 - x1 >= jatekos_min_szel:
                emb.append(((x1, y1, x2, y2), np.asarray(mp, np.float32), poz_kivagas(frame, (x1, y1, x2, y2))))
        # póz mindenkire egy kötegben (mint a futásban, poz_becsles): (rel a dobozhoz mérve, konfidencia)
        pozok = [None] * len(emb)
        kv = [k for k, e in enumerate(emb) if e[2] is not None]
        if kv:
            pres = poz_futtat([emb[k][2][0] for k in kv])
            for k, r in zip(kv, pres):
                (x1, y1, x2, y2), _, (crop, px1, py1) = emb[k]
                if r.keypoints is None or r.keypoints.conf is None or len(r.keypoints.xy) == 0:
                    continue
                kxy, kcf = r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()
                ctr = r.boxes.xywh.cpu().numpy()[:, :2]
                ch, cw = crop.shape[:2]
                j = int(np.argmin([np.hypot(q[0] - cw / 2.0, q[1] - ch / 2.0) for q in ctr]))
                bw, bh = max(1, x2 - x1), max(1, y2 - y1)
                pozok[k] = (np.stack([(px1 + kxy[j][:, 0] - x1) / bw, (py1 + kxy[j][:, 1] - y1) / bh], axis=1),
                            kcf[j].copy())
        for ((x1, y1, x2, y2), mp, _), poz in zip(emb, pozok):
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            on = None
            if hom_inv is not None:
                fp = cv2.perspectiveTransform(np.float32([[[(x1 + x2) / 2.0, y2]]]), hom_inv).reshape(2)
                on = bool(np.all(np.isfinite(fp)) and not tilos_helyen((float(fp[0]), float(fp[1])), ref=True))
            pm = DobozMaszk(mp, x1, y1, x2, y2, w, h)
            jz = mez_zona(pm, mp, x1, x2)                 # a mezszín, ha nincs póz
            # mezszín: mint a futásban (detekcio) - a törzsnégyszög a játékos maszkjával, bőr nélkül;
            # biztos póz nélkül a maszkból vágott mezzóna (mez_zona), bőr nélkül
            sav = poz_sav(x1, y1, x2, y2, bw, bh, w, h, poz)
            pr = None
            if sav is not None:
                tx1, tx2, ty1, ty2, sm = sav
                er = (pm.kivag(ty1, ty2, tx1, tx2) > 0) & (sm > 0)
                skin = cv2.inRange(hsv_frame[ty1:ty2, tx1:tx2], bor_also, bor_felso) > 0
                pr = fo_szin(lab_frame[ty1:ty2, tx1:tx2][er & ~skin])
            elif jz is not None:
                zx, zy, zm = jz
                zh, zw = zm.shape[:2]
                skin = cv2.inRange(hsv_frame[zy:zy + zh, zx:zx + zw], bor_also, bor_felso) > 0
                pr = fo_szin(lab_frame[zy:zy + zh, zx:zx + zw][(zm > 0) & ~skin])
            if pr is None:
                continue
            # comb és lábszár sávja: mint a futásban - póz-pontokból a comb és a lábszár közepe, különben
            # dobozarányosan; levágott embernél nem mérhető
            pants = None
            truncated = y2 >= h - levagott_szel_px
            legs = lab_pontok((x1, y1, x2, y2), None, poz)
            thigh = lab_szakasz(legs, 11, 13) if legs else None
            shank = lab_szakasz(legs, 13, 15) if legs else None
            up = lo = None
            if thigh is not None or shank is not None:
                if thigh is not None:
                    (_, ay_), (_, by_) = thigh
                    up = sav_lab(lab_frame, pm, x1, x2, ay_ + 0.25 * (by_ - ay_), ay_ + 0.75 * (by_ - ay_), kern,
                                 min_pixels=15)
                if shank is not None:
                    (_, ay_), (_, by_) = shank
                    lo = sav_lab(lab_frame, pm, x1, x2, ay_ + 0.25 * (by_ - ay_), ay_ + 0.75 * (by_ - ay_), kern,
                                 min_pixels=15)
            elif not truncated:
                up = sav_lab(lab_frame, pm, x1, x2, y1 + bh * biro_felso_y0, y1 + bh * biro_felso_y1, kern)
                lo = sav_lab(lab_frame, pm, x1, x2, y1 + bh * biro_also_y0, y1 + bh * biro_also_y1, kern)
            if up is not None and lo is not None:
                pants = biro_nadrag(up, lo)               # ugyanaz a szabály, mint a futásban
            cpos = (float(fp[0]), float(fp[1])) if (hom_inv is not None and np.all(np.isfinite(fp))) else None
            # ül-e: mint a futásban - a pálya szélén / kívül a pózból (comb / törzs < ul_comb_ul), a pályán kívül a
            # nem levágott, ul_arany_max-szorosnál nem magasabb, mint széles doboz is
            ul = False
            if cpos is not None:
                if szelen(cpos) and poz is not None and ules_pont(poz[0], poz[1]) is True:
                    ul = True
                if palya_tav(cpos) > 0.0 and not truncated and bh < ul_arany_max * bw:
                    ul = True
            samples.append({'lab': pr, 'on': on, 'pants': pants, 'pos': cpos, 'ul': ul})
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    use = [s for s in samples if s['on'] is not False]     # pályán (vagy pálya nélkül: mind)
    if len(use) < 20:
        print("[AUTO-SZÍN] Kevés minta a csapatszínekhez.")
        return None
    palettes = belso_csoportok(use)
    if palettes is None:
        print("[AUTO-SZÍN] Nem sikerült a csapatszíneket szétválasztani.")
    return palettes


def belso_tav(pos):
    # A talppont távolsága a pálya szélétől befelé (cm): (alapvonaltól, oldalvonaltól); kint negatív.
    cx, cy = pos
    return min(cx, palya_hossz - cx), min(cy, palya_szel - cy)


def belso_csoportok(use):
    # 1) a pálya belsejében állók mezszíne -> 2 csoport (K-means, a világosság fél súllyal); a világosabb csoport a
    # T0; a csapatszín a csoport mediánja. 2) bíró: csak a vonal mellett állók közül, aki nem ül, hosszú fekete
    # nadrágja és nem fekete felsője van, és egyik csapat színét sem viseli; a bíró színe ezek mediánja.
    inner = []
    for j, s in enumerate(use):
        s['inner'] = None
        if s.get('pos') is not None:
            dxi, dyi = belso_tav(s['pos'])
            s['inner'] = bool(dxi >= auto_belso_alap_cm and dyi >= auto_belso_oldal_cm)
            if s['inner']:
                inner.append(j)
    if len(inner) < auto_belso_min:
        print(f"[AUTO-SZÍN] Kevés belső minta (kell {auto_belso_min}; nincs pálya?)")
        return None
    ww = np.array([auto_belso_l_suly, 1.0, 1.0], np.float32)
    fm = np.array([s['lab'] for s in use], np.float32)
    fi_ = fm[inner] * ww
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.5)
    _, lbi, _ = cv2.kmeans(fi_, 2, None, crit, 10, cv2.KMEANS_PP_CENTERS)
    lbi = lbi.ravel()
    inner = np.array(inner)
    # a világosabb csoport a T0 (a keret0-ba ezért a világosabb mezű csapat számai kerülnek)
    l0 = np.median(fm[inner[lbi == 0], 0])
    l1 = np.median(fm[inner[lbi == 1], 0])
    c_t0 = 0 if l0 >= l1 else 1
    how = f"belső sáv, 2 csoport; a világosabb a T0 (L {max(l0, l1):.0f} / {min(l0, l1):.0f})"
    team_idx = {0: inner[lbi == c_t0], 1: inner[lbi == 1 - c_t0]}
    for t in (0, 1):
        if len(team_idx[t]) < 0.1 * len(inner):
            print(f"[AUTO-SZÍN] FIGYELEM: a {'T0' if t == 0 else 'T1'} csoport nagyon kicsi ({len(team_idx[t])} minta)")

    def pal(idx):
        return {'primary': np.median(fm[list(idx)], axis=0).astype(np.float32)}
    # csapatszín: a csoport összes tagjának mediánja
    palettes = {t: pal(team_idx[t]) for t in (0, 1)}
    # címkék: a belső csoportok tagjai a saját csapatukat kapják (0, 1); bírót csak a vonal mellett állók közül
    # keresünk: az oldalvonaltól legfeljebb auto_biro_oldal_cm-re (befelé vagy kifelé), vagy az alapvonal mögött
    # legfeljebb auto_biro_alap_cm-re álló, aki (1) nem ül, (2) hosszú fekete nadrágja van, (3) a felsője nem fekete
    # (világosabb a fekete nadrág határánál: a csupa feketében álló edző, stáb nem bíró), (4) egyik csapat színét sem
    # viseli (mindkét csapatszíntől szin_tur-nál messzebb). Mindenki más 2 (nem vizsgált / egyéb).
    lb = np.full(len(use), 2, int)
    for t in (0, 1):
        lb[team_idx[t]] = t
    cc = np.array([palettes[0]['primary'], palettes[1]['primary']], np.float32)
    for j, s in enumerate(use):
        if s.get('pos') is None:
            continue
        dx, dy = belso_tav(s['pos'])                 # a pálya belsejébe mérve; negatív = kint
        if not ((abs(dy) <= auto_biro_oldal_cm and dx >= -auto_biro_alap_cm) or
                (-auto_biro_alap_cm <= dx <= 0.0 and dy >= -auto_biro_oldal_cm)):
            continue                                 # nem a vonal mellett áll: nem vizsgáljuk
        d = np.linalg.norm((cc - fm[j]) * ww, axis=1)
        if not s['ul'] and s['pants'] and float(fm[j][0]) > biro_nadrag_l_max and bool(np.all(d > szin_tur)):
            lb[j] = -1
    ref_idx = np.where(lb == -1)[0]
    ref_ok = len(ref_idx) >= auto_biro_min
    if ref_ok:
        palettes['ref'] = pal(ref_idx)
    n_ref = int(np.sum(lb == -1))
    if ref_ok:
        ref_how = f"{n_ref} vonal melletti, nem ülő, fekete nadrágos, nem fekete felsős, csapatszínt nem viselő ember"
    else:
        palettes['ref'] = {'primary': np.array([125.0, 128.0, 128.0], dtype=np.float32)}
        ref_how = f"alapértelmezett szürke (csak {n_ref} bírói minta)"
    print(f"[AUTO-SZÍN] T0/T1: {how} | bíró: {ref_how}")
    return palettes




# 11. Követés és szerepek

# 11.1 Alap követés: csak a YOLO model.track ID-ja

class Jatekos:
    # egy YOLO-ID = egy játékos. Csak állapotot gyűjt hozzá (szerep, mezszám), a párosításba nem szól bele.

    def __init__(self, det, kocka):
        self.id = det['yolo_id']
        self.yolo_id = det['yolo_id']
        self.role_voter = SzerepSzavazo()
        self.torso_rel = None
        self.hattal = False
        self.last_attempt = None
        self.recent_reads = deque(maxlen=12)
        self.update(det, kocka)

    def update(self, det, kocka):
        self.box = det['box']
        self.contour = det.get('contour')
        self.pos_cm = det.get('court_pos')          # nyers vetítés, simítás nélkül
        self.role_voter.add(det['team'])
        # a mezszám-olvasáshoz használt szerep a hozzárendelésből jön (előző képkocka); egy új követés első
        # kockájában, hozzárendelés előtt, a képkocka saját szavazata
        self.role = getattr(self, 'final_role', None) or det['team']
        self.last_frame = kocka
        self.missed = 0

def hely_val(role, court_pos):
    # helyzet szerinti valószínűség szerepenként.
    if court_pos is None:
        return 0.8                                     # nincs homográfia: semleges
    dx, dy = palyan_kivul_cm(court_pos)
    over = max(dx / kint_alapv_cm, dy / kint_oldal_cm)
    if role == 'ref':
        cx, cy = court_pos
        depth = min(cx, palya_hossz - cx, cy, palya_szel - cy)     # távolság a legközelebbi határvonaltól (bent)
        if depth <= biro_vonal_sav_cm:
            return 1.0
        return float(np.clip(1.0 - 0.7 * (depth - biro_vonal_sav_cm) / biro_mely_cm, 0.3, 1.0))
    if over <= 0:
        return 1.0                                     # játékos (vagy ismeretlen) a pályán
    return float(np.clip(1.0 - 0.7 * over, 0.3, 1.0))


def csuklok(tr, box, kocka):
    # A csuklók (COCO 9, 10) a kocka pózából, a mostani dobozhoz igazítva; [] ha nincs póz.
    full = getattr(tr, 'pose_full', None)
    if full is None or getattr(tr, 'pose_frame', None) != kocka:
        return []
    rel, conf = full
    x1, y1, x2, y2 = box
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    return [(x1 + rel[i][0] * bw, y1 + rel[i][1] * bh) for i in (9, 10) if conf[i] >= birt_csuklo_konf]




def szerep_val(tr):
    # szerepenkénti illeszkedés egy emberre (0..1, abszolút – nem egymáshoz normálva): illeszkedés(szerep) =
    # szerep-szavazat aránya (a szavazóablakban) x helyzet(szerep). Visszatér: illeszkedés szerepenként
    votes = tr.role_voter.votes
    n = float(len(votes)) or 1.0
    col = {r: sum(1 for v in votes if v == r) / n for r in (0, 1, 'ref')}
    pos = {r: hely_val(r, tr.pos_cm) for r in (0, 1, 'ref')}
    return {r: col[r] * pos[r] for r in (0, 1, 'ref')}


biro_helyek = ('ref_side0', 'ref_side1', 'ref_base')


def biro_zona(court_pos, slot):
    # mennyire illik egy bíró a zónához: 'ref_side0' (y=0 oldalvonal), 'ref_side1' (y=palya_szel oldalvonal),
    # 'ref_base' (bármelyik alapvonal). 1 = illik, biro_zona_buntetes = nem illik.
    if (court_pos is None):
        return 1.0
    cx, cy = court_pos
    d = {'ref_side0': abs(cy), 'ref_side1': abs(palya_szel - cy), 'ref_base': min(abs(cx), abs(palya_hossz - cx))}
    return 1.0 if d[slot] <= min(d.values()) + biro_zona_sarok_cm else biro_zona_buntetes


def szerepek(trs):
    # optimális hozzárendelés (magyar módszer): 5 T0 + 5 T1 + 3 bíró hely + 'kiesik'. Költség = -ln(szavazatarány x
    # hely szerinti szorzó); a bírói helyek zónákhoz kötöttek (két oldalvonal + alapvonal). Visszatér: {track: szerep vagy None}
    if not trs:
        return {}
    slots = [r for r, q in egys_kvota.items() if not ((r == 'ref')) for _ in range(q)]
    if egys_kvota.get('ref'):
        slots += list(biro_helyek[:egys_kvota['ref']])   # zónás bírói helyek
    n, m = len(trs), len(slots)
    cost = np.zeros((n, m + n))
    drop = -np.log(egys_min_pont)
    for i, tr in enumerate(trs):
        pr = szerep_val(tr)
        for j, slot in enumerate(slots):
            r = 'ref' if slot in biro_helyek else slot
            p = pr[r]
            if slot in biro_helyek:
                p *= biro_zona(tr.pos_cm, slot)
            cost[i, j] = -np.log(max(p, 1e-9))
        cost[i, m:] = drop + 1e-3 * i                  # "kiesik" oszlopok
    rows, cols = linear_sum_assignment(cost)
    out = {}
    for i, j in zip(rows, cols):
        if j < m:
            out[trs[i]] = 'ref' if slots[j] in biro_helyek else slots[j]
        else:
            out[trs[i]] = None                         # kiesett
    return out




def video_fps():
    return float(allapot.fps or 60)


def visszakot_tav(tr, det, kocka):
    # az új detekció és a nemrég eltűnt track pályán mért távolsága (cm), ha visszaköthető; különben None
    gap = kocka - tr.last_frame
    fpsv = video_fps()
    if gap < 1 or gap > koveto_puffer_mp * fpsv:
        return None
    # csapat: ha mindkettő biztosan más csapat, nem lehet ugyanaz
    if tr.role in (0, 1) and det.get('team') in (0, 1) and det['team'] != tr.role and det.get('p_role', 0) > 0.5:
        return None
    # hely: csak pályahellyel (homográfia nélkül nem kötünk vissza)
    pos = det.get('court_pos')
    if pos is None or tr.pos_cm is None:
        return None
    d = float(np.hypot(pos[0] - tr.pos_cm[0], pos[1] - tr.pos_cm[1]))
    return d if d <= visszakot_kapu_cm else None


class Koveto:
    # a játékosok követése: az azonosítót a YOLO-követő adja, ehhez gyűjtjük a szerepet és a mezszámot, és
    # a nemrég eltűnt emberekhez visszakötjük az új azonosítókat

    def __init__(self):
        self.by_id = {}
        self.tracks = []

    def mind(self):
        return self.tracks

    def _egyedi(self):
        out, seen = [], set()
        for tr in self.by_id.values():
            if id(tr) not in seen:
                seen.add(id(tr))
                out.append(tr)
        return out

    def parosit(self, dets, kocka):
        pairs, seen = [], set()           # seen: a ma frissített trackek (id(track))
        yolo_dets = list(dets)

        # 1. YOLO-detekciók: a követő ID-ja dönt
        # előbb az ismert ID-k (hogy azok a trackek ne legyenek visszaköthetők), utána az újak; az ismertek közül
        # előbb az, amelyikkel a játékos létrejött (ha egy visszakötés miatt két ID mutat rá, az állapot az övé)
        yolo_dets.sort(key=lambda d: (d['yolo_id'] not in self.by_id,
                                      getattr(self.by_id.get(d['yolo_id']), 'id', None) != d['yolo_id']))
        for det in yolo_dets:
            yid = det['yolo_id']
            tr = self.by_id.get(yid)
            if (tr is None):
                # új YOLO-ID: van-e a közelben nemrég eltűnt ember? -> annak az ID-ja folytatódik
                best, best_d = None, None
                for t in self._egyedi():
                    if id(t) in seen or t.missed == 0:
                        continue
                    d = visszakot_tav(t, det, kocka)
                    if d is not None and (best_d is None or d < best_d):   # a legközelebbi
                        best, best_d = t, d
                if best is not None:
                    tr = best
                    self.by_id[yid] = tr
                    tr.yolo_id = yid
                    tr.update(det, kocka)
                    det['id'] = tr.id
                    seen.add(id(tr))
                    pairs.append((tr, det))
                    continue
            if tr is not None and id(tr) in seen:
                # két YOLO-ID mutat ugyanarra a játékosra (egy korábbi visszakötés miatt), és ezen a kockán mindkettő
                # látszik: két ember. Az állapot az eredeti azonosítónál marad (őt vettük előre), ez az ID új
                # játékosként folytatja
                tr = None
            if tr is None:
                tr = Jatekos(det, kocka)
                self.by_id[yid] = tr
            else:
                tr.yolo_id = yid                   # a póz és a mezszám a most látott YOLO-ID szerint
                tr.update(det, kocka)
            det['id'] = tr.id
            seen.add(id(tr))
            pairs.append((tr, det))

        # 2. akit most nem láttunk: hiány; ha a YOLO pufferén túl van, elfelejtjük (minden kulcsával együtt)
        for tr in self._egyedi():
            if id(tr) in seen:
                continue
            tr.missed += 1
            if tr.missed > koveto_puffer:
                for k in [k for k, v in self.by_id.items() if v is tr]:
                    del self.by_id[k]
        self.tracks = self._egyedi()
        return pairs

    def lezar(self, kocka):
        out = []
        live = [tr for tr in self.tracks if tr.missed == 0]
        # szerep-hozzárendelés: a túl sok bíróból / csapattagból a valószínűbb szerepbe kerül át,
        # kiesni csak az fog, akinek minden szerepre kicsi az esélye
        res = szerepek(live)
        shown = []
        for tr in live:
            r = res[tr]
            if r is None:
                continue
            tr.final_role = r
            tr.role = r
            shown.append(tr)
        for tr in shown:
            box = tr.box
            if tr.contour is not None and len(tr.contour) >= 3:
                contour = np.ascontiguousarray(tr.contour, dtype=np.int32)
            else:
                x1, y1, x2, y2 = box
                contour = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)
            out.append({
                'id': tr.id,
                'team': tr.role,
                'box': box,
                'court_pos': tr.pos_cm,
                'center': (int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2)),
                'contour': contour,
                'wrists': csuklok(tr, box, kocka),
            })
        return out


# 12. Labda és birtoklás

class LabdaKoveto:
    def __init__(self):
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1.0
        # a mérési zaj ~0: észleléskor a szűrő helye pontosan az észlelt hely, a szűrő csak a sebességet becsüli,
        # és ebből a következő keresési terület (kivágás = kapu) középpontját jósolja
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-4
        kf.errorCovPost = np.eye(4, dtype=np.float32) * 10.0
        self.kf = kf
        self.active = False
        self.radius = 15.0
        self.missed = 0
        self.since_full = 0
        self.net_cache = []

    def _keres(self, img, ox, oy, imgsz, conf):
        res = labda_modell.predict(img, conf=conf, imgsz=imgsz, verbose=False, **modell_kw(labda_modell))[0]
        balls, others = [], []
        boxes = res.boxes.xyxy.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), cls, c in zip(boxes, clss, confs):
            label = res.names[int(cls)]
            bx = (int(x1 + ox), int(y1 + oy), int(x2 + ox), int(y2 + oy))
            if label == "ball":
                cx, cy = (bx[0] + bx[2]) / 2.0, (bx[1] + bx[3]) / 2.0
                r = max(bx[2] - bx[0], bx[3] - bx[1]) / 2.0
                balls.append((float(c), cx, cy, r, bx))
            elif label in labda_halo_stilus:
                others.append((label, bx))
        return balls, others

    @staticmethod
    def _kapuban(x, y, pred, fel):
        # a kapu a jóslat körüli négyzet (ugyanaz, mint a modellnek adott kivágás)
        return pred is not None and max(abs(x - pred[0]), abs(y - pred[1])) <= fel

    def _halon_kivul(self, b):
        # nincs a háló dobozában (a gyűrű tövét a modell erősen is labdának láthatja)
        return not any(nb[0] - 5 <= b[1] <= nb[2] + 5 and nb[1] - 5 <= b[2] <= nb[3] + 5 for _, nb in self.net_cache)

    def lep(self, frame):
        h, w = frame.shape[:2]
        pred, speed = None, 0.0
        if self.active:
            p = self.kf.predict()
            pred = (float(p[0, 0]), float(p[1, 0]))
            speed = float(np.hypot(p[2, 0], p[3, 0]))

        # a kapu: a jóslat körüli négyzet fele. Ebben keres a modell is (kivágás), és csak az ebbe eső labda a
        # követés folytatása. Legalább labda_roi_nativ_fel, gyors labdánál a sugárral és a sebességgel nő.
        fel = max(labda_roi_nativ_fel, 1.5 * (self.radius * 4 + speed * 2))

        use_full = (not self.active) or (self.since_full >= labda_teljes_minden)
        if self.active:      # sűrűbb teljes kép, ha bizonytalan a követés
            if self.missed >= labda_hiany_teljes:
                use_full = True
            elif getattr(self, 'last_conf', 1.0) < labda_gyenge_konf and self.since_full >= labda_gyenge_teljes_minden:
                use_full = True
        if use_full:
            balls, others = self._keres(frame, 0, 0, labda_keres_meret, labda_teljes_konf)
            self.net_cache = [o for o in others if o[0] == "net"]
            self.since_full = 0
        else:
            # a kapu négyzete eredeti felbontásban (nincs nagyítás): a labda megtartja valódi pixelméretét
            half = int(fel)
            cx_, cy_ = int(np.clip(pred[0], 0, w - 1)), int(np.clip(pred[1], 0, h - 1))
            x0, y0 = max(0, min(cx_ - half, w - 2 * half)), max(0, min(cy_ - half, h - 2 * half))
            x1, y1 = min(w, x0 + 2 * half), min(h, y0 + 2 * half)
            imgsz = int(np.clip(np.ceil(max(y1 - y0, x1 - x0) / 32.0) * 32, labda_roi_nativ_meret, 1280))
            balls, others = self._keres(frame[y0:y1, x0:x1], x0, y0, imgsz, labda_roi_konf_v4)
            self.since_full += 1

        # választás (hihetőség):
        # - követés közben a kapun (négyzeten) belüli legerősebb a folytatás; teljes képes keresésnél a kapun kívüli
        #   találatra csak akkor állunk át, ha legalább labda_szabad_konf erős, nincs a háló dobozában, és
        #   labda_valt_szel-lel erősebb a kapun belülinél (a gyűrű töve, egy néző feje ne vegye át a követést);
        # - ha nincs követett labda, vagy a kapuban nincs semmi: új követés a legerősebb, nem a háló dobozában lévő
        #   találatból (a teljes képes keresés küszöbe, labda_teljes_konf felett; repülés közben a labda úgyis a kapuban van)
        chosen = None
        in_gate = [b for b in balls if self._kapuban(b[1], b[2], pred, fel)] if self.active else []
        if in_gate:
            chosen = max(in_gate, key=lambda b: b[0])
            if use_full:
                kint = [b for b in balls if b not in in_gate and b[0] >= labda_szabad_konf and self._halon_kivul(b)]
                if kint:
                    best = max(kint, key=lambda b: b[0])
                    if best[0] >= chosen[0] + labda_valt_szel:
                        chosen = best
                        self.active = False
        elif use_full:
            uj = [b for b in balls if self._halon_kivul(b)]
            if uj:
                chosen = max(uj, key=lambda b: b[0])
                self.active = False

        ball_data = None
        draw_color, draw_text, draw_box = labda_halo_stilus["ball"][0], None, None

        if chosen is not None:
            c, cx, cy, r, bx = chosen
            if not self.active:
                self.kf.statePost = np.array([[cx], [cy], [0], [0]], dtype=np.float32)
                self.kf.errorCovPost = np.eye(4, dtype=np.float32) * 10.0
                self.active = True
            else:
                self.kf.correct(np.array([[cx], [cy]], dtype=np.float32))
            self.radius = r                                  # az aktuális detekció sugara
            self.missed = 0
            self.last_conf = float(c)                    # a labda-detekció konfidenciája
            ball_data = (int(cx), int(cy), max(int(self.radius), 1), True)
            draw_text, draw_box = f"BALL {c:.2f}", bx
        elif self.active:
            self.kf.statePost = self.kf.statePre.copy()
            self.kf.errorCovPost = self.kf.errorCovPre.copy()      # a jóslat a becslés (állandó sebességgel)
            self.missed += 1
            if self.missed > labda_max_hiany:
                self.active = False
            elif self.missed <= labda_sodrodas_vissza:
                px, py = float(self.kf.statePost[0, 0]), float(self.kf.statePost[1, 0])
                r = int(self.radius)
                ball_data = (int(px), int(py), max(r, 1), False)
                draw_color, draw_text = (160, 160, 160), "BALL (pred)"
                draw_box = (int(px - r), int(py - r), int(px + r), int(py + r))

        self.last_draw = {                         # [2MENET] amit ebben a kockában rajzolunk (a 2. menet újrarajzolja)
            'objs': [(label, tuple(int(v) for v in bx[:4]), labda_halo_stilus[label][0], labda_halo_stilus[label][1])
                     for label, bx in self.net_cache + [o for o in others if o[0] != "net"]],
            'box': None if draw_box is None else tuple(int(v) for v in draw_box[:4]),
            'text': draw_text, 'color': draw_color}
        # a rajzolás külön (draw_last), a tiszta képre itt nem rajzolunk

        return ball_data


labda_koveto = LabdaKoveto()


def labda_lepes(frame):
    return labda_koveto.lep(frame)


class Birtoklas:
    # labdabirtoklás képkockánként: ki érinti a labdát, és ki birtokolja (időben megerősítve)

    def __init__(self, fps=60):
        fps = float(fps or 60)
        self.megerosit = max(1, int(round(birt_megerosit_mp * fps)))   # képkockában
        self.elveszit = max(1, int(round(birt_elveszit_mp * fps)))
        self.jelolt, self.jelolt_n = None, 0      # a mostani érintő, és hány kockája folyamatosan az
        self.senki_n = 0                           # hány kockája nem érinti senki
        self.current_possessor_id = None

    @staticmethod
    def _tavolsag(p, bx, by):
        # a labda távolsága a játékostól: a közelebbi csuklótól, csuklópont nélkül a testkörvonaltól (bent: 0)
        wr = p.get('wrists') or []
        if wr:
            return min(float(np.hypot(bx - wx, by - wy)) for wx, wy in wr)
        contour = p.get('contour')
        if contour is None or not isinstance(contour, np.ndarray) or len(contour) < 3:
            x1, y1, x2, y2 = p['box']
            contour = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)
        d = cv2.pointPolygonTest(np.ascontiguousarray(contour, dtype=np.int32), (float(bx), float(by)), True)
        return max(0.0, -float(d))

    def update(self, ball_data, players):
        # 1. a kocka érintője: a legközelebbi csapatjátékos, ha legfeljebb birt_erint_r labdasugárnyira van
        erinto = None
        if ball_data is not None and players:
            bx, by, r, _ = ball_data
            r = max(float(r), 4.0)
            tav = [(self._tavolsag(p, bx, by), p['id']) for p in players]
            tav = [t for t in tav if t[0] <= birt_erint_r * r]
            if tav:
                erinto = min(tav)[1]
        # 2. folyamatosság számlálása
        if erinto is not None and erinto == self.jelolt:
            self.jelolt_n += 1
        else:
            self.jelolt, self.jelolt_n = erinto, (1 if erinto is not None else 0)
        self.senki_n = self.senki_n + 1 if erinto is None else 0
        # 3. megszerzés / váltás: legalább birt_megerosit_mp ideig folyamatosan érintő
        if erinto is not None and erinto != self.current_possessor_id and self.jelolt_n >= self.megerosit:
            self.current_possessor_id = erinto
        # 4. elvesztés: birt_elveszit_mp ideig senki nem érinti
        if self.senki_n >= self.elveszit:
            self.current_possessor_id = None
        return self.current_possessor_id


# 13. Második menet: darabok és láncok

# darabolás
csapat_ablak_mp = 0.5           # a csapatcímke mozgó többségi szavazásának ablaka (mp)
csapat_min_futas_mp = 0.33      # ennél rövidebb (mp) csapat-szakasz beolvad a szomszédjába
min_szeg_mp = 0.13              # ennél rövidebb (mp) darab nem önálló
vagas_szunet_mp = 0.33          # a csapatcímke simítása az ennél hosszabb (mp) szünetekkel elválasztott blokkokon külön is
szam_min_biz = 2.0               # a darab számához legalább ennyi bizonyíték (az olvasatok konfidenciájának összege) ...
szam_foleny = 2.0                # ... és a második legjobbnak legalább ennyiszerese
atfed_tur_mp = 0.055            # két lánc legfeljebb ennyi ideig (mp) fedhet át az összefűzéshez
szam_vagas_min_suly = 0.6        # számváltás-vágás: csak az ennél magabiztosabb olvasatok számítanak,
szam_vagas_min_n = 2             # ... mindkét oldalon legalább ennyi olvasat a saját számából,
szam_vagas_min_ossz = 1.5        # ... legalább ekkora összsúllyal,
szam_vagas_tisztasag = 0.75      # ... és a súly legalább ennyi része a saját szám
dupla_tartalmaz = 0.7            # kettős detekció: a kisebb doboz legalább ennyire benne van a nagyobban ...
dupla_csusztat_mp = 0.5          # ... és legfeljebb ennyi ideig élnek együtt
egyedi_max_szunet_mp = 0.4       # egyértelmű folytatás: legfeljebb ekkora szünet,
egyedi_kot_cm = 200.0            # ... a vég és a kezdet legfeljebb ennyire (pályán),
egyedi_szabad_cm = 120.0         # ... ennyin belül nincs más azonos csapatú ember,
egyedi_arany = 3.0               # ... és a legközelebbi másik legalább ennyiszer messzebb van

# összefűzés
kot_max_szunet_mp = 1.5          # mohó összefűzés: legfeljebb ekkora szünet (mint a kitöltés, kitolt_max_mp)
kot_seb_cms = 650.0              # két összefűzött darab között senki nem mozoghat ennél gyorsabban (cm/s) ...
kot_raadas_cm = 150.0            # ... + ennyi tűrés; minden összefűzésre érvényes (lanc_hiheto is)
kot_max_kolts = 1.0
nyitott_osszevon_suly = 0.5      # a kétjegyű szám egyik jegyére szóló (csonka) olvasat ennyit ér a kétjegyűnek,
nyitott_osszevon_min = 0.3       # ... ha a kétjegyű saját bizonyítéka legalább ennyiszerese a csonkáénak


# 13.1 Darabolás trackletekre (2. lépés)
class Darab:
    __slots__ = ('old_id', 'team', 'idx', 'pos', 'box', 'num', 'num_ev', 'chain')

    def __init__(self, old_id, team):
        self.old_id, self.team = old_id, team
        self.idx, self.pos, self.box = [], [], []
        self.num, self.num_ev, self.chain = None, {}, None

    @property
    def start(self):
        return self.idx[0]

    @property
    def end(self):
        return self.idx[-1]


def csapat_kulcs(t):
    return 'R' if t == 'ref' else t


aktiv_keret = set()      # a futás kereteinek összes száma (a masodik_menet tölti ki)


def hatas_biz(ev):
    # a kétjegyű szám egyik jegyére szóló (csonka) olvasat a kétjegyűhöz számít (nyitott_osszevon_suly), ha annak is
    # van érdemi bizonyítéka. Ha az egyjegyű szám maga is szerepel a keretben (pl. #3 és #23 egy csapatban), nem csonka
    # olvasat, nem vonjuk össze.
    if (not ev):
        return dict(ev)
    out = {n: (v) for n, v in ev.items() if v > 0}
    singles = [n for n in out if len(n) == 1 and n not in aktiv_keret]
    for d in singles:
        hosts = [n for n in out if len(n) == 2 and d in n and ev.get(n, 0.0) >= nyitott_osszevon_min * ev.get(d, 0.0)]
        if not hosts:
            continue
        h = max(hosts, key=lambda n: ev[n])
        out[h] += nyitott_osszevon_suly * ev[d]
        out.pop(d, None)
    return out


def szam_dont(ev):
    # A bizonyítékból a szám (vagy None) a szokásos feltételekkel (szam_min_biz, szam_foleny).
    e = hatas_biz(ev)
    if not e:
        return None
    ranked = sorted(e.items(), key=lambda kv: -kv[1])
    e1 = ranked[0][1]
    e2 = ranked[1][1] if len(ranked) > 1 else 0.0
    return ranked[0][0] if e1 >= szam_min_biz and e1 >= szam_foleny * e2 else None


def szam_vagasok(recs):
    # A rekordlista (képkocka-sorrendben) azon pozíciói, ahol új darabot kell kezdeni, mert a nyers mezszám-
    # olvasatok szerint előtte és utána két különböző ember volt (mindkét oldal 'tiszta').
    rd = []
    for k, (_, p) in enumerate(recs):
        for n, w in (p.get('reads') or ()):
            if n and float(w) >= szam_vagas_min_suly:
                rd.append((k, n, float(w)))
    cuts = set()

    def side(lst):
        tot = defaultdict(float)
        cnt = Counter()
        for _, n, w in lst:
            tot[n] += w
            cnt[n] += 1
        if not tot:
            return None
        top = max(tot, key=lambda n: tot[n])
        pur = tot[top] / sum(tot.values())
        ok = cnt[top] >= szam_vagas_min_n and tot[top] >= szam_vagas_min_ossz and pur >= szam_vagas_tisztasag
        return top, pur, ok

    def rec(lst):
        best = None
        for j in range(1, len(lst)):
            a, b = side(lst[:j]), side(lst[j:])
            if a and b and a[2] and b[2] and a[0] != b[0]:
                sc = a[1] + b[1]
                if best is None or sc > best[0]:
                    best = (sc, j)
        if best is None:
            return
        j = best[1]
        kl, kr = lst[j - 1][0], lst[j][0]
        cuts.add((kl + kr + 1) // 2)              # a két olvasat közötti rekord: innen új darab
        rec(lst[:j])
        rec(lst[j:])

    if (len(rd) >= 2 * szam_vagas_min_n):
        rec(rd)
    return cuts


def csapat_simit(labels):
    # mozgó többségi szavazás a csapatcímkére + a rövid szakaszok beolvasztása a hosszabb szomszédba
    half = csapat_ablak // 2
    sm = []
    for k in range(len(labels)):
        win = [l for l in labels[max(0, k - half):k + half + 1] if l is not None]
        sm.append(Counter(win).most_common(1)[0][0] if win else None)
    changed = True
    while changed:
        changed = False
        rr, s = [], 0
        for k in range(1, len(sm) + 1):
            if k == len(sm) or sm[k] != sm[s]:
                rr.append((s, k))
                s = k
        if len(rr) <= 1:
            break
        for j, (a, b) in enumerate(rr):
            if b - a < csapat_min_futas:
                left = rr[j - 1] if j > 0 else None
                right = rr[j + 1] if j + 1 < len(rr) else None
                nb = max([x for x in (left, right) if x is not None], key=lambda x: x[1] - x[0])
                lab = sm[nb[0]]
                if lab != sm[a]:
                    for k in range(a, b):
                        sm[k] = lab
                    changed = True
                break
    return sm


def darabok(frames, homok, roster):
    by_id = defaultdict(list)       # régi ID -> [(képkocka-index, rekord)]
    for i, fr in enumerate(frames):
        for p in fr['players']:
            by_id[p['id']].append((i, p))
    segs = []
    for old_id, recs in by_id.items():
        recs.sort(key=lambda r: r[0])
        labels = [csapat_kulcs(p.get('team')) for _, p in recs]
        # a csapatcímke simítása a hosszú szünetekkel elválasztott blokkokon belül: szünet után a YOLO az ID-t gyakran
        # másik emberre adja; azt a blokkot simítjuk külön, amelynek nyers többségi csapatát az egész ID-n futó
        # simítás felülírná
        sm = csapat_simit(labels)
        b0 = 0
        for k in range(1, len(recs) + 1):
            if k == len(recs) or recs[k][0] - recs[k - 1][0] > vagas_szunet:
                ba, bb = b0, k
                b0 = k
                if (ba, bb) == (0, len(recs)) or bb - ba < min_szeg:
                    continue
                raw = [l for l in labels[ba:bb] if l is not None]
                if not raw:
                    continue
                raw_maj = Counter(raw).most_common(1)[0][0]
                sm_maj = Counter(sm[ba:bb]).most_common(1)[0][0]
                if raw_maj != sm_maj:
                    sm[ba:bb] = csapat_simit(labels[ba:bb])
        # darabolás a csapatváltásoknál
        cuts = szam_vagasok(recs)
        cur = None
        for k_rec, ((i, p), lab) in enumerate(zip(recs, sm)):
            num_split = cur is not None and lab == cur.team and k_rec in cuts
            if cur is None or lab != cur.team or num_split:
                if cur is not None:
                    segs.append(cur)
                cur = Darab(old_id, lab)
            cur.idx.append(i)
            # pozíció újravetítése a simított H-val (a talppont képpontja a nyers H-ból jön vissza)
            pos = None
            cp, hom_nyers, hom_s = p.get('court_pos'), frames[i].get('H'), homok[i]
            if cp is not None:
                if hom_nyers is not None and hom_s is not None:
                    try:
                        foot = vetit(hom_nyers, [cp])
                        pos = tuple(vetit(np.linalg.inv(hom_s), foot)[0])
                    except np.linalg.LinAlgError:
                        pos = tuple(cp)
                else:
                    pos = tuple(cp)
            cur.pos.append(pos)
            cur.box.append(tuple(int(v) for v in p['box']))
            if lab in (0, 1):
                ros = set(roster.get(lab, ()))
                for n, w in (p.get('reads') or ()):          # a nyers mezszám-olvasatok
                    if n and (not ros or n in ros):
                        cur.num_ev[n] = cur.num_ev.get(n, 0.0) + float(w)
        if cur is not None:
            segs.append(cur)
    out = []
    for s in segs:
        if s.team is None:
            continue
        if len(s.idx) < min_szeg:
            continue
        if s.num_ev:
            s.num = szam_dont(s.num_ev)
        out.append(s)
    return out


# 13.2 Játékosláncok (3–4. lépés)
class Lanc:
    def __init__(self, cid, seg):
        self.cid = cid
        self.team = seg.team
        self.num = seg.num
        self.segs = [seg]
        self.frames = set(seg.idx)
        self.boxes = dict(zip(seg.idx, seg.box))
        seg.chain = self

    def atfed(self, other):
        # az egyszerre látott kockák száma – a kockák nélkül (amikor a két doboz ugyanazon az emberen van).
        n = 0
        for f in self.frames & other.frames:
            if not ugyanaz(self.boxes.get(f), other.boxes.get(f)):
                n += 1
        return n

    def beolvaszt(self, other):
        for s in other.segs:
            s.chain = self
        self.segs += other.segs
        self.frames |= other.frames
        for f, b in other.boxes.items():
            self.boxes.setdefault(f, b)
        if self.num is None:
            self.num = other.num

    @property
    def start(self):
        return min(self.frames)


def lanc_hiheto(ma, mb, fps):
    # összefűzhető-e a két lánc: időrendben egymás után következő (a két láncból származó) darabjai között a
    # pályán megtett távolság belefér-e a kot_seb_cms sebességbe (+ kot_raadas_cm tűrés).
    ida = {id(x) for x in ma.segs}
    ss = sorted(ma.segs + mb.segs, key=lambda x: x.start)
    for x, y in zip(ss, ss[1:]):
        if (id(x) in ida) == (id(y) in ida):
            continue                                 # ugyanabból a láncból: azt már korábban elfogadtuk
        gap = y.start - x.end
        if gap <= 0:
            continue                                 # átfedés: azt az atfed kezeli
        pa = veg_allapot(x, True)
        pb = veg_allapot(y, False)
        if pa is None or pb is None:
            continue
        if float(np.hypot(pa[0] - pb[0], pa[1] - pb[1])) > kot_seb_cms * gap / float(fps) + kot_raadas_cm:
            return False
    return True


def ugyanaz(a, b):
    if a is None or b is None:
        return False
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return False
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return iw * ih >= dupla_tartalmaz * max(small, 1)


def veg_allapot(seg, at_end, k=5):
    # A darab utolsó (vagy első) néhány ismert pályapozíciójának átlaga (None, ha nincs).
    rng = range(len(seg.idx) - 1, -1, -1) if at_end else range(len(seg.idx))
    pts, fr = [], None
    for j in rng:
        if seg.pos[j] is not None:
            pts.append(seg.pos[j])
            fr = seg.idx[j] if fr is None else fr
            if len(pts) >= k:
                break
    return np.mean(pts, axis=0) if pts else None


def szam_utkozes(sa, sb):
    # valódi számütközés: mindkét darabnak van száma, eltérnek, és egyik darab olvasatai között sincs érdemben
    # (a saját számának legalább 30%-a) a másik száma. (Ha van, a 11/0-szerű olvasási tévesztés valószínűbb.)
    if sa.num is None or sb.num is None or sa.num == sb.num:
        return False
    ea, eb = sa.num_ev, sb.num_ev
    return eb.get(sa.num, 0.0) < 0.3 * eb.get(sb.num, 0.25) and ea.get(sb.num, 0.0) < 0.3 * ea.get(sa.num, 0.25)


def ujraszamoz(c):
    # az összefűzött lánc darabjainak közös mezszám-döntése a bizonyítékok összegéből.
    ev = defaultdict(float)
    for x in c.segs:
        for n, e in x.num_ev.items():
            ev[n] += e
    num = szam_dont(ev) if ev else None
    for x in c.segs:
        x.num = num
    c.num = num


def egyertelmu(segs, alive, fps):
    by_frame = defaultdict(list)
    for sg in segs:
        for k, i in enumerate(sg.idx):
            by_frame[i].append((sg, k))
    max_gap = max(1, int(egyedi_max_szunet_mp * fps))
    order = sorted(segs, key=lambda x: x.end)
    for sa in order:
        cands = []
        for sb in segs:
            if sb is sa or sb.team != sa.team or sb.chain is sa.chain:
                continue
            gap = sb.start - sa.end
            if gap < 1 or gap > max_gap:
                continue
            if szam_utkozes(sa, sb):
                continue
            pa = veg_allapot(sa, True)
            pb = veg_allapot(sb, False)
            if pa is None or pb is None:                # pályahely nélkül nem kötünk
                continue
            d = float(np.hypot(pa[0] - pb[0], pa[1] - pb[1]))
            if d > egyedi_kot_cm:
                continue
            cands.append((d, sb, pa))
        if len(cands) != 1:
            continue                              # több lehetséges folytatás: nem egyértelmű
        d, sb, pa = cands[0]
        # a csatlakozásnál (sa vége.. sb eleje) nincs-e más azonos csapatú ember a közelben: a legközelebbi másik
        # legalább egyedi_arany-szor messzebb legyen, mint a folytatás (és ne legyen közvetlenül mellette)
        crowded = False
        for i in range(sa.end, sb.start + 1):
            for o, k in by_frame.get(i, ()):
                if o is sa or o is sb or o.team != sa.team or o.chain is sa.chain or o.chain is sb.chain:
                    continue
                po = o.pos[k]
                if po is None:
                    continue
                do = float(np.hypot(po[0] - pa[0], po[1] - pa[1]))
                crowded = do < max(egyedi_szabad_cm, egyedi_arany * d)
                if crowded:
                    break
            if crowded:
                break
        if crowded:
            continue
        ma, mb = sa.chain, sb.chain
        if ma is mb or ma.atfed(mb) > atfed_tur:
            continue
        if ma.num is not None and mb.num is not None and ma.num != mb.num and \
                any(szam_utkozes(x, y) for x in ma.segs for y in mb.segs if x.num and y.num):
            continue
        if not lanc_hiheto(ma, mb, fps):
            continue
        ma.beolvaszt(mb)
        alive.pop(mb.cid, None)
        ujraszamoz(ma)


def lancok(segs, fps):
    chains = [Lanc(i, s) for i, s in enumerate(segs)]
    alive = {c.cid: c for c in chains}

    # (2) rövid szünetű, egyértelmű folytatások összekötése (nincs a közelben más azonos csapatú ember)
    egyertelmu(segs, alive, fps)

    # (3) azonos csapat + azonos mezszám -> egy játékos (a legerősebb bizonyítékú darabtól kezdve)
    groups = defaultdict(list)
    for s in segs:
        if s.num is not None:
            groups[(s.team, s.num)].append(s)
    for ss in groups.values():
        ss.sort(key=lambda s: -s.num_ev.get(s.num, 0.0))
        host = ss[0].chain
        for s in ss[1:]:
            c = s.chain
            if c is host:
                continue
            if host.atfed(c) <= atfed_tur and lanc_hiheto(host, c, fps):
                host.beolvaszt(c)
                alive.pop(c.cid, None)
            else:
                s.num = None                  # egyszerre két azonos számú: a gyengébbik elveszti a számát
                c.num = None if all(x.num is None for x in c.segs) else c.num

    # (4) mohó tér-idő összefűzés: mindig a legolcsóbb megengedett párt fűzzük, amíg van ilyen
    max_gap = int(kot_max_szunet_mp * fps)
    bad_pairs = set()
    while True:
        best = None
        cl = list(alive.values())
        for ma in cl:
            for mb in cl:
                if ma is mb or ma.team != mb.team or (ma.cid, mb.cid) in bad_pairs:
                    continue
                if ma.num is not None and mb.num is not None and ma.num != mb.num:
                    continue
                if ma.atfed(mb) > atfed_tur:
                    continue
                # A valamelyik darabjának vége -> B valamelyik darabjának eleje
                for sa in ma.segs:
                    for sb in mb.segs:
                        gap = sb.start - sa.end
                        if gap > max_gap:
                            continue
                        if gap < -atfed_tur:
                            # a két darab egymásba csúszik: elfogadjuk, ha a közös szakaszon (a hiányzó kockák nélkül) a két doboz
                            # ugyanazon az emberen van, és rövid az átfedés
                            if (-gap > dupla_csusztat_mp * fps):
                                continue
                            bsa, bsb = dict(zip(sa.idx, sa.box)), dict(zip(sb.idx, sb.box))
                            if sum(1 for f in set(bsa) & set(bsb) if not ugyanaz(bsa[f], bsb[f])) > atfed_tur:
                                continue
                        pa = veg_allapot(sa, True)
                        pb = veg_allapot(sb, False)
                        if pa is None or pb is None:    # pályahely nélkül nem kötünk
                            continue
                        gs = max(gap, 1) / fps
                        d = float(np.hypot(pa[0] - pb[0], pa[1] - pb[1]))
                        allowed = kot_seb_cms * gs + kot_raadas_cm
                        if d > allowed:
                            continue
                        cost = d / allowed + 0.25 * gs
                        if ma.num is not None and mb.num is not None:
                            cost *= 0.5          # azonos szám: kifejezetten jó jel
                        if cost <= kot_max_kolts and (best is None or cost < best[0]):
                            best = (cost, ma, mb)
        if best is None:
            break
        _, ma, mb = best
        if not lanc_hiheto(ma, mb, fps):
            bad_pairs.add((ma.cid, mb.cid))
            continue
        ma.beolvaszt(mb)
        alive.pop(mb.cid, None)
    return list(alive.values())


# 14. Statisztika

# 14.1 Beállítások
birt_rejtett_max_mp = 4.0          # a játékosnál eltűnő és ugyanott felbukkanó labda legfeljebb ennyi ideig végig nála
birt_kitolt_max_mp = 8.0           # két birtoklása között (közben senki másé) legfeljebb ennyi ideig nála maradt,
birt_kitolt_resz = 0.6             # ... ha a közben látott labdahelyzetek legalább ekkora része nála volt
birt_rejtett_kozel = 1.0           # "nála": a doboza szélességének ennyiszeresén belül
birt_valt_min_mp = 0.7             # a másik csapathoz kerülő birtoklás csak ennyi ideig tartva számít
birt_azonos_csapat_min_mp = 0.7    # csapaton belül is (kivéve, ha utána dobás jön)
birt_doboz_szel_x = 0.15           # a doboz szélességének ennyivel kijjebb is "nála" (pattintás a test mellett)
birt_doboz_egyedul_mp = 1.0        # ilyen hosszú "labda a testénél" szakasz önmagában is birtoklás; a rövidebb
                                   # csak akkor, ha az első menet is ugyanannak a játékosnak adta a labdát
birt_doboz_kot_mp = 0.5            # ... legfeljebb ennyi szünettel
birt_doboz_becs_max_mp = 0.1    # becsült labdahelyzet is számít, ha az utolsó észlelés óta legfeljebb ennyi idő (mp) telt el
birt_elkap_min_mp = 0.1            # elkapás: legalább ennyi ideig nem látszott a labda ...
birt_elkap_max_mp = 1.5            # ... és legfeljebb ennyi ideig, majd nála bukkant fel
birt_elkap_fent = 0.10             # "nála bukkan fel": a dobozán belül, a teteje fölött ennyivel (magasság-arány) is
birt_elkap_eler = 0.5              # "felé repült": eltűnéskor a dobozától legfeljebb a magassága ennyiszeresére ...
birt_elkap_kozelit_n = 4           # ... és az utolsó ennyi helyzetben közeledett hozzá
birt_elkap_megerosit_mp = 0.25     # a felbukkanás után ennyi ideig nála kell maradnia a labdának

dobas_ablak_mp = 3.0               # az elengedés után ennyi időn belül kell a gyűrűhöz érnie a labdának
dobas_gyuru_kozel_sz = 0.9         # "a gyűrű közelében": a háló-doboztól legfeljebb ennyi doboz-szélességre ...
dobas_gyuru_kozel_kocka = 2        # ... legalább ennyi kockán át
kosar_utan_mp = 4.0                # sikeres kosár után ennyi ideig a szerző csapat érintései nem birtoklások
dobas_max_repul_mp = 2.2           # ennél hosszabb repülés: ismeretlen dobó (a mért dobások: 0,02-1,9 mp)
kosar_min_kocka = 2                # "labda a kosárban" legalább ennyi kockán = sikeres dobás

golpassz_max_tart_mp = 2.5         # gólpassz: a dobó legfeljebb ennyi ideig tarthatta a labdát ...
golpassz_max_szunet_mp = 2.0       # ... és a passz legfeljebb ennyi ideig repülhetett
passz_max_szunet_mp = 2.5          # passz: a két birtoklás között legfeljebb ennyi idő
szerzes_max_szunet_mp = 2.0        # labdaszerzés: legfeljebb ennyi idő (különben csak labdaeladás)
lepattano_max_mp = 4.0             # lepattanó: a kihagyott dobás után ennyi időn belül szerzett labda
arva_visszanez_mp = 1.0            # birtoklás nélküli dobás: ennyi időben visszanézve keressük a dobót

esemeny_mutat_mp = 2.0             # a videón ennyi ideig látszik egy esemény felirata


def harmas(pos):
    # 3 pontos-e a dobás a dobó pályapozíciója alapján (a közelebbi kosárhoz mérve).
    if pos is None:
        return None
    x, y = pos
    left = x < palya_hossz / 2
    bx = x if left else palya_hossz - x          # távolság az alapvonaltól
    if bx <= harom_sarok_x:                      # sarok: az egyenes szakasz
        return y < harom_sarok_y or y > palya_szel - harom_sarok_y
    return float(np.hypot(bx - gyuru_x, y - gyuru_y)) > harom_r


def gyuru_tav(pos):
    if pos is None:
        return None
    x, y = pos
    bx = x if x < palya_hossz / 2 else palya_hossz - x
    return float(np.hypot(bx - gyuru_x, y - gyuru_y))


# 14.2 Birtoklási szakaszok
def hely(frames):
    pos_of = defaultdict(dict)                     # cid -> {kocka-index: pozíció}
    for i, fr in enumerate(frames):
        for p in fr['players']:
            pos_of[p['cid']][i] = p.get('pos')

    def pos_at(cid, i):
        d = pos_of.get(cid, {})
        for k in range(0, 15):                     # a legközelebbi ismert pozíció
            for j in (i - k, i + k):
                if d.get(j) is not None:
                    return d[j]
        return None
    return pos_at


def labda_kozos(frames, a, b, cid):
    # az [a, b] kockákon az észlelt labdahelyzetek közül hány volt a játékosnál (doboza körül), és hány
    # észlelés volt összesen (ahol a játékos is látszott). Visszatér: (nála, összes) – ha a játékos egyáltalán
    # nem látszik egy észlelt labdás kockán, az 'összes'-be számít (nem tudjuk, nála volt-e).
    w, tot = 0, 0
    for i in range(max(0, a), min(len(frames) - 1, b) + 1):
        fr = frames[i]
        bl = fr.get('ball')
        if not bl or not bl[3]:
            continue
        tot += 1
        me = next((p for p in fr['players'] if p['cid'] == cid), None)
        if me is None:
            continue
        x1, y1, x2, y2 = me['box']
        bw, bh = x2 - x1, y2 - y1
        if x1 - birt_rejtett_kozel * bw <= bl[0] <= x2 + birt_rejtett_kozel * bw and y1 - 0.3 * bh <= bl[1] <= y2 + 0.2 * bh:
            w += 1
    return w, tot


def labda_rejtett(frames, a, b, cid):
    # igaz, ha az [a, b] kockákon a labdát sehol máshol nem láttuk (nem volt észlelés, vagy csak a játékos
    # testén / közvetlenül mellette). Ilyenkor a labda nagy valószínűséggel végig a játékosnál volt (takarás,
    # testtel fedve).
    for i in range(max(0, a), min(len(frames) - 1, b) + 1):
        fr = frames[i]
        bl = fr.get('ball')
        if not bl or not bl[3]:          # nincs (valódi) észlelés: nem tudunk ellene semmit
            continue
        me = next((p for p in fr['players'] if p['cid'] == cid), None)
        if me is None:
            return False                 # a labdát látjuk, de a játékost nem: nem dönthető el
        x1, y1, x2, y2 = me['box']
        w, h = x2 - x1, y2 - y1
        if not (x1 - birt_rejtett_kozel * w <= bl[0] <= x2 + birt_rejtett_kozel * w and
                y1 - 0.3 * h <= bl[1] <= y2 + 0.2 * h):
            return False                 # máshol láttuk a labdát -> nem nála volt
    return True


def labda_dobozban(fr, since_det):
    # annak a (csapat 0/1) játékosnak a cid-je, akinek a testénél egyértelműen a labda van, különben None.
    bl = fr.get('ball')
    if not bl or (not bl[3] and since_det > birt_doboz_becs_max):
        return None
    hits = []
    for p in fr['players']:
        if p.get('team') not in (0, 1):
            continue
        x1, y1, x2, y2 = p['box']
        w = x2 - x1
        if x1 - birt_doboz_szel_x * w <= bl[0] <= x2 + birt_doboz_szel_x * w and y1 <= bl[1] <= y2:
            cx = (x1 + x2) / 2.0
            hits.append((abs(bl[0] - cx) / max(w, 1), p['cid']))
    if len(hits) == 1:
        return hits[0][1]
    if len(hits) >= 2:
        hits.sort()
        if hits[0][0] < 0.25 and hits[1][0] > 0.6:     # az egyiknek a közepén, a másiknak a szélén
            return hits[0][1]
    return None


def doboz_tav(bl, box):
    x1, y1, x2, y2 = box
    return float(np.hypot(max(x1 - bl[0], 0, bl[0] - x2), max(y1 - bl[1], 0, bl[1] - y2)))


def elkapo(fr):
    # az a (csapat 0/1) játékos, akinek a testénél (a doboz teteje fölött birt_elkap_fent-nyival is)
    # egyértelműen a labda van; több jelöltnél a doboza közepéhez legközelebbi, ha a többi a szélén van.
    bl = fr.get('ball')
    if not bl:
        return None
    hits = []
    for p in fr['players']:
        if p.get('team') not in (0, 1):
            continue
        x1, y1, x2, y2 = p['box']
        w, h = x2 - x1, y2 - y1
        if x1 - birt_doboz_szel_x * w <= bl[0] <= x2 + birt_doboz_szel_x * w and y1 - birt_elkap_fent * h <= bl[1] <= y2:
            hits.append((abs(bl[0] - (x1 + x2) / 2.0) / max(w, 1), p['cid']))
    if len(hits) == 1:
        return hits[0][1]
    hits.sort()
    if len(hits) >= 2 and hits[0][0] < 0.25 and hits[1][0] > 0.6:
        return hits[0][1]
    return None


def rejtett_elkapas(frames, poss, fps):
    # A labda eltűnt (nem észleltük), majd egy játékosnál bukkant fel, és eltűnése előtt felé tartott: a
    # köztes kockákon nála volt (a teste takarta, amikor elkapta). Csak a birtokos nélküli kockákat tölti ki.
    n = len(frames)
    det = [bool(fr.get('ball') and fr['ball'][3]) for fr in frames]
    gmin, gmax = max(1, int(birt_elkap_min_mp * fps)), int(birt_elkap_max_mp * fps)
    i = 0
    while i < n:
        if det[i] or i == 0 or not det[i - 1]:
            i += 1
            continue
        d = i - 1                                         # utolsó látott kocka
        r = i
        while r < n and not det[r]:
            r += 1
        gap = r - d - 1
        i = r
        if r >= n or gap < gmin or gap > gmax or any(poss[k] is not None for k in range(d + 1, r)):
            continue
        cid = elkapo(frames[r])
        if cid is None:
            continue
        pd = next((p for p in frames[d]['players'] if p['cid'] == cid), None)
        if pd is None:
            continue
        h = pd['box'][3] - pd['box'][1]
        if doboz_tav(frames[d]['ball'], pd['box']) > birt_elkap_eler * h:
            continue
        seen = [k for k in range(d, -1, -1) if det[k]][:birt_elkap_kozelit_n]
        dists = []
        for k in seen:
            pk = next((p for p in frames[k]['players'] if p['cid'] == cid), None)
            if pk is not None:
                dists.append(doboz_tav(frames[k]['ball'], pk['box']))
        if len(dists) < 2 or dists[0] > dists[-1]:      # dists[0] = legutolsó: közelebb kell lennie, mint korábban
            continue
        # a felbukkanás után a labdának nála kell maradnia: ha a következő
        # birt_elkap_megerosit_mp alatt egy észlelt labda messze van tőle, a felbukkanás téves észlelés volt
        bad = False
        for k in range(r, min(n, r + int(birt_elkap_megerosit_mp * fps) + 1)):
            if not det[k]:
                continue
            pk = next((p for p in frames[k]['players'] if p['cid'] == cid), None)
            if pk is None or doboz_tav(frames[k]['ball'], pk['box']) > birt_elkap_eler * (pk['box'][3] - pk['box'][1]):
                bad = True
                break
        if bad:
            continue
        for k in range(d + 1, r + 1):
            if poss[k] is None:
                poss[k] = cid
    return poss


def birtok_dobozzal(frames, fps):
    # képkockánkénti birtokos: az első menet döntése, kiegészítve a 'labda egyértelműen a testénél' kockákkal
    # (lásd a birt_doboz_* beállításokat). Visszatér: lista (cid vagy None) kockánként.
    p1 = [fr.get('poss') for fr in frames]
    box = [None] * len(frames)
    since_det, rims = 10 ** 6, []
    for i, fr in enumerate(frames):
        bl = fr.get('ball')
        since_det = 0 if (bl and bl[3]) else since_det + 1
        rims = gyuru_dobozok(fr) or rims
        if p1[i] is None and not labda_gyurunel(fr, rims):          # a gyűrűnél lévő labda nem birtoklás
            box[i] = labda_dobozban(fr, since_det)
    link = int(birt_doboz_kot_mp * fps)
    alone = int(birt_doboz_egyedul_mp * fps)
    out = list(p1)
    i, n = 0, len(frames)
    while i < n:
        if box[i] is None:
            i += 1
            continue
        cid, a, b, j = box[i], i, i, i + 1
        while j < n and (box[j] == cid or (box[j] is None and p1[j] is None and j - b <= 3)):
            if box[j] == cid:
                b = j
            j += 1
        nxt = next((p1[k] for k in range(b + 1, min(n, b + 1 + link)) if p1[k] is not None), None)
        ok = (b - a + 1 >= alone) or nxt == cid
        if ok:
            for k in range(a, b + 1):
                if out[k] is None:
                    out[k] = cid
        i = b + 1
    out = rejtett_elkapas(frames, out, fps)
    return out


def birtok_szakaszok(frames, fps):
    # [(első kocka-index, utolsó kocka-index, cid, csapat)] – szűrt, összevont birtoklási szakaszok
    poss = birtok_dobozzal(frames, fps)
    raw, cur = [], None
    for i, fr in enumerate(frames):
        k = poss[i]
        if cur is None or k != cur[2]:
            if cur is not None and cur[2] is not None:
                raw.append(cur)
            cur = [i, i, k]
        else:
            cur[1] = i
    if cur is not None and cur[2] is not None:
        raw.append(cur)
    team_of = {}
    for fr in frames:
        for p in fr['players']:
            team_of[p['cid']] = p['team']
    hidden_max = int(birt_rejtett_max_mp * fps)
    merged = szakasz_osszevon(raw, frames, fps, hidden_max)
    # a 2. menet által kitöltött kockák (poss_fill) meghosszabbíthatnak egy elismert birtoklást, de a
    # birtokosváltási küszöbökbe (switch / SAME_TEAM) nem számítanak: egy rövid, hibás első menetes birtoklást nem
    # tolhatnak a küszöb fölé
    filled = [bool(fr.get('poss_fill')) for fr in frames]

    def dur(m):
        return sum(1 for k in range(m[0], m[1] + 1) if not filled[k])

    # rövid csapatváltás = nem valódi birtoklás (a labda a védő mellett repült el) -> eldobjuk, és újra összevonunk
    sw_min = max(1, int(birt_valt_min_mp * fps))
    kept = []
    for j, m in enumerate(merged):
        ref = kept[-1] if kept else next((x for x in merged[j + 1:] if dur(x) >= sw_min), None)
        if dur(m) < sw_min and ref is not None and team_of.get(ref[2]) != team_of.get(m[2]):
            continue
        kept.append(m)
    # csapaton belül is: rövid köztes "birtoklás" a passz útjában = nem birtoklás, ha utána nem dobás jön
    # (itt a kitöltött kockák is számítanak: csapaton belül nincs labdaszerzés, amit egy hibás kitöltés hamisíthatna)
    st_min = max(1, int(birt_azonos_csapat_min_mp * fps))
    win = int(dobas_ablak_mp * fps)
    kept2 = []
    for j, m in enumerate(kept):
        prev = kept2[-1] if kept2 else None
        nxt = kept[j + 1] if j + 1 < len(kept) else None
        if prev is not None and nxt is not None and (m[1] - m[0] + 1) < st_min \
                and team_of.get(prev[2]) == team_of.get(m[2]) and prev[2] != m[2]:
            near, made, _ = repules(frames, m[1] + 1, min(nxt[0] - 1 + int(0.5 * fps), m[1] + win))
            if not (made >= kosar_min_kocka or near >= dobas_gyuru_kozel_kocka):
                continue
        kept2.append(m)
    kept = kept2
    if len(kept) != len(merged):
        merged = szakasz_osszevon([[a, b, c3] for a, b, _, c3 in kept], frames, fps, hidden_max)
    return [(a, b, cid, team_of.get(cid)) for a, b, cid, _ in merged]


def szakasz_osszevon(spells, frames, fps, hidden_max):
    # ugyanannak a játékosnak egymást követő birtoklásait egy szakasszá vonja, ha közben a labda végig nála lehetett:
    # a köztes kockákon máshol nem láttuk (legfeljebb hidden_max ideig), vagy a látott labdahelyzetek legalább
    # birt_kitolt_resz része nála volt (legfeljebb birt_kitolt_max_mp ideig). Ha közben a labda a kosárban volt,
    # az dobás volt (a dobónál marad a labda): a két szakasz külön marad.
    fill_max = int(birt_kitolt_max_mp * fps)
    merged = []
    for s in spells:
        # merged elemei: [eleje, vége, cid, cid]
        if merged and merged[-1][2] == s[2]:
            a_, b_ = merged[-1][1] + 1, s[0] - 1
            gap = s[0] - merged[-1][1] - 1
            if repules(frames, a_, b_)[1] < kosar_min_kocka:
                fill_ok = False
                if gap <= fill_max:
                    w_, t_ = labda_kozos(frames, a_, b_, s[2])
                    fill_ok = (t_ == 0 and gap <= hidden_max) or (t_ > 0 and w_ >= birt_kitolt_resz * t_)
                if fill_ok or (gap <= hidden_max and labda_rejtett(frames, a_, b_, s[2])):
                    merged[-1][1] = s[1]
                    continue
        merged.append([s[0], s[1], s[2], s[2]])
    return merged


# 14.3 Kosár-közeliség, sikeres dobás
def gyuru_dobozok(fr):
    return [tuple(o[1]) for o in fr.get('objs', []) if o[0] == 'net']


def kosar_jelek(fr):
    return any(o[0] == 'ball_in_basket' for o in fr.get('objs', []))


def labda_gyurunel(fr, last_rims):
    b = fr.get('ball')
    rims = gyuru_dobozok(fr) or last_rims
    if b is None or not rims:
        return False
    bx, by = b[0], b[1]
    for x1, y1, x2, y2 in rims:
        w = max(1, x2 - x1)
        m = dobas_gyuru_kozel_sz * w
        if x1 - m <= bx <= x2 + m and y1 - 1.5 * m <= by <= y2 + 0.5 * m:
            return True
    return False


def utolso_gyuru(frames, a, b):
    # az [a, b] tartományban az utolsó kocka, amikor a labda a gyűrű közelében volt (vagy None).
    last, rims = None, []
    for i in range(max(0, a), min(len(frames) - 1, b) + 1):
        r = gyuru_dobozok(frames[i])
        if r:
            rims = r
        if labda_gyurunel(frames[i], rims):
            last = i
    return last


def repules(frames, a, b):
    # A [a, b] kocka-tartományban (labda a levegőben / gazdátlan): közel ért-e a gyűrűhöz, és látszott-e
    # 'labda a kosárban'. Visszaad: (gyűrű-közeli kockák száma, kosár-kockák száma, első kosár-kocka).
    near, made, first_made, rims = 0, 0, None, []
    above = False                      # dobás csak felülről érkező labdával (a gyűrű alatt elmenő passz nem dobás)
    for i in range(max(0, a), min(len(frames) - 1, b) + 1):
        fr = frames[i]
        r = gyuru_dobozok(fr)
        if r:
            rims = r
        bl = fr.get('ball')
        if not above and bl is not None and rims and bl[1] < min(rb[1] for rb in rims):
            above = True                       # a labda a gyűrű magassága fölött járt
        if labda_gyurunel(fr, rims) and above:
            near += 1
        if kosar_jelek(fr):
            made += 1
            first_made = i if first_made is None else first_made
    return near, made, first_made


# 14.4 Események
def szamol(data):
    palya_beall(data.get('court_type', 'nba'))
    frames, fps = data['frames'], float(data.get('fps') or 60.0)
    meta = data['players']                         # cid -> {'team', 'num'}
    pos_at = hely(frames)
    spells = birtok_szakaszok(frames, fps)

    events = []

    def ev(i, kind, cid=None, other=None, **kw):
        e = {'i': i, 'f': frames[i]['f'], 't': frames[i]['f'] / fps, 'tipus': kind, 'cid': cid, 'masik': other}
        e.update(kw)
        events.append(e)
        return e

    win = int(dobas_ablak_mp * fps)

    def shot_flight(k, spl):
        a1 = spl[k][1]
        nxt = spl[k + 1] if k + 1 < len(spl) else None
        # a labda elengedése után: a következő birtoklásig (vagy legfeljebb a dobás-ablakig) nézzük a repülést
        f_end = (nxt[0] - 1) if nxt else min(len(frames) - 1, a1 + win)
        near, made, first_made = repules(frames, a1 + 1, min(f_end, a1 + win))
        # sikeres dobás: a "labda a kosárban" a következő birtoklás után is látszhat (a kosár alatt elkapják)
        if made < kosar_min_kocka and nxt is not None:
            _, made2, fm2 = repules(frames, a1 + 1, min(a1 + win, nxt[0] + int(0.5 * fps)))
            if made2 >= kosar_min_kocka:
                made, first_made = made2, fm2
        return near, made, first_made

    # sikeres kosár után a labda a másik csapaté (bedobás): a szerző csapat ezt követő rövid "birtoklásai" (hálóból
    # kieső, pattanó labda) nem birtoklások, és a bedobás nem labdaszerzés / labdaeladás
    inbound_after = set()                          # a spells-beli indexek, ahol a birtoklás bedobással kezdődik
    keep, k = [], 0
    lim = int(kosar_utan_mp * fps)
    while k < len(spells):
        keep.append(spells[k])
        _, a1, _, team = spells[k]
        if team in (0, 1):
            _, made_, _fm = shot_flight(k, spells)
            if made_ >= kosar_min_kocka:
                t0 = _fm if _fm is not None else a1        # a labda a hálóban: innen mérjük az időt
                j = k + 1
                while j < len(spells) and spells[j][3] == team and spells[j][0] - t0 <= lim:
                    j += 1
                if j < len(spells) and spells[j][3] in (0, 1) and spells[j][3] != team:
                    inbound_after.add(len(keep))       # a következő megtartott birtoklás a bedobás
                k = j
                continue
        k += 1
    spells = keep
    n = len(spells)
    k = 0
    while k < n:
        a0, a1, cid, team = spells[k]
        nxt = spells[k + 1] if k + 1 < n else None
        near, made, first_made = shot_flight(k, spells)
        is_shot = made >= kosar_min_kocka or near >= dobas_gyuru_kozel_kocka
        shooter = cid
        if is_shot and team in (0, 1):
            # ha a labda az elengedés után túl sokára ér a gyűrűhöz, közben más dobott (ismeretlen dobó)
            f_end = (nxt[0] - 1) if nxt else min(len(frames) - 1, a1 + win)
            r0 = elso_gyuru(frames, a1 + 1, min(f_end, a1 + win))
            if r0 is not None and (r0 - a1) / fps > dobas_max_repul_mp:
                shooter = -1 - team
                meta.setdefault(shooter, {'team': team, 'num': None, 'ismeretlen': True})
                ev(a1, 'PASSZ', cid, shooter, repules_mp=None)
        if is_shot and team in (0, 1):
            p = None if shooter < 0 else pos_at(shooter, a1)
            three = harmas(p)
            ok = made >= kosar_min_kocka
            shot = ev(a1, 'DOBAS', shooter, None, sikeres=ok, harom=bool(three), pos=p,
                      tav_m=None if p is None else round(gyuru_tav(p) / 100.0, 1),
                      pont=(3 if three else 2) if ok else 0)
            if ok and first_made is not None:
                shot['i_show'] = first_made          # a videón akkor jelenjen meg, amikor a labda a gyűrűben van
            # gólpassz: az előző szakasz ugyanabból a csapatból, rövid repüléssel, és a dobó nem tartotta sokáig
            if ok and k > 0 and shooter >= 0:
                _, pa1, pcid, pteam = spells[k - 1]
                hold = (a1 - a0) / fps
                gap = (a0 - pa1) / fps
                if pteam == team and pcid != cid and hold <= golpassz_max_tart_mp and gap <= golpassz_max_szunet_mp:
                    shot['golpassz'] = pcid
                    ev(pa1, 'GOLPASSZ', pcid, cid)
            # lepattanó: sikertelen dobás után a következő birtokos; az időt a labda utolsó gyűrűnél töltött kockájától
            # mérjük (nem az elengedéstől)
            t_ref = a1
            if (nxt is not None):
                lr = utolso_gyuru(frames, a1 + 1, nxt[0] - 1)
                if lr is not None:
                    t_ref = max(a1, lr)
            if not ok and nxt is not None and (nxt[0] - t_ref) / fps <= lepattano_max_mp and nxt[3] in (0, 1):
                ev(nxt[0], 'LEPATTANO', nxt[2], shooter, tamado=(nxt[3] == team))
        elif nxt is not None and team in (0, 1) and nxt[3] in (0, 1) and nxt[2] != cid:
            gap = (nxt[0] - a1) / fps
            if nxt[3] == team:
                if gap <= passz_max_szunet_mp:
                    ev(a1, 'PASSZ', cid, nxt[2], repules_mp=round(gap, 2))
            elif (k + 1) not in inbound_after:
                ev(a1, 'LABDAELADAS', cid, nxt[2])
                if gap <= szerzes_max_szunet_mp:
                    ev(nxt[0], 'LABDASZERZES', nxt[2], cid)
        k += 1
    arva_dobasok(frames, fps, spells, events, ev, pos_at)
    events.sort(key=lambda e: e['i'])
    return events, spells


def elso_gyuru(frames, a, b):
    # az [a, b] tartomány első kockája, ahol a labda a gyűrű közelében van (vagy None).
    rims = []
    for i in range(max(0, a), min(len(frames) - 1, b) + 1):
        rims = gyuru_dobozok(frames[i]) or rims
        if labda_gyurunel(frames[i], rims):
            return i
    return None


def indito(fr):
    # akinek a testénél (a feje fölött is) a labda van; több jelöltnél a labdához legközelebbi dobozközép, ha
    # az egyértelműen közelebb van (a szoros védő doboza is átfedhet a dobóéval).
    bl = fr.get('ball')
    if not bl:
        return None
    hits = []
    for p in fr['players']:
        if p.get('team') not in (0, 1):
            continue
        x1, y1, x2, y2 = p['box']
        w, h = x2 - x1, y2 - y1
        if x1 - birt_doboz_szel_x * w <= bl[0] <= x2 + birt_doboz_szel_x * w and y1 - birt_elkap_fent * h <= bl[1] <= y2:
            hits.append((abs(bl[0] - (x1 + x2) / 2.0) / max(w, 1), p['cid']))
    if not hits:
        return None
    hits.sort()
    if len(hits) == 1 or (hits[0][0] < 0.2 and hits[1][0] - hits[0][0] > 0.3):
        return hits[0][1]
    return None


def arva_dobasok(frames, fps, spells, events, ev, pos_at):
    # A labda a gyűrűhöz ért, de nem követte birtoklást dobásként. A felszállás előtti arva_visszanez_mp-ben
    # megkeressük, kinek a testénél volt utoljára egyértelműen a labda: az ő dobása.
    n = len(frames)
    win = int(dobas_ablak_mp * fps)
    shots = [e['i'] for e in events if e['tipus'] == 'DOBAS']
    near, rims = [False] * n, []
    for i, fr in enumerate(frames):
        rims = gyuru_dobozok(fr) or rims
        bl = fr.get('ball')
        near[i] = bool(bl and bl[3] and labda_gyurunel(fr, rims))
    i = 0
    gap = int(0.3 * fps)
    while i < n:
        if not near[i]:
            i += 1
            continue
        r0 = r1 = i
        j = i + 1
        while j < n and j - r1 <= gap:
            if near[j]:
                r1 = j
            j += 1
        i = j
        cnt = sum(near[r0:r1 + 1])
        if cnt < dobas_gyuru_kozel_kocka:
            continue
        if any(a1 < r0 <= a1 + win + int(1.0 * fps) or abs(a1 - r0) <= int(1.5 * fps) for a1 in shots):
            continue                                   # ezt a dobást már megtaláltuk (vagy a közelében van egy)
        if any(a0 <= r0 <= a1 + int(0.2 * fps) for a0, a1, _c, _t in spells):
            continue                                   # a gyűrűnél valaki a kezében tartotta (nem repülő labda)
        lo = max(0, r0 - int(arva_visszanez_mp * fps))
        if any(lo <= a1 < r0 for a0, a1, _c, _t in spells):
            continue                                   # közben volt birtoklás: a szokásos szabály dönt
        owner, launch = None, None
        for k in range(r0 - 1, lo - 1, -1):
            o = indito(frames[k])
            if o is not None:
                owner, launch = o, k
                break
        if owner is None:
            continue
        team = next((p['team'] for p in frames[launch]['players'] if p['cid'] == owner), None)
        if team not in (0, 1):
            continue
        _near, made, first_made = repules(frames, launch + 1, min(n - 1, r1 + int(0.5 * fps)))
        ok = made >= kosar_min_kocka
        p = pos_at(owner, launch)
        three = harmas(p)
        e = ev(launch, 'DOBAS', owner, None, sikeres=ok, harom=bool(three), pos=p,
               tav_m=None if p is None else round(gyuru_tav(p) / 100.0, 1),
               pont=(3 if three else 2) if ok else 0, gazdatlan=True)
        if ok and first_made is not None:
            e['i_show'] = first_made
        shots.append(launch)
        if not ok:
            nxt = next((sp for sp in spells if sp[0] > r1), None)
            if nxt is not None and (nxt[0] - r1) / fps <= lepattano_max_mp and nxt[3] in (0, 1):
                ev(nxt[0], 'LEPATTANO', nxt[2], owner, tamado=(nxt[3] == team))


# 14.5 Összesítés, kiírás
def jatekos_nev(meta, cid):
    m = meta.get(cid, {})
    t = m.get('team')
    if m.get('ismeretlen'):
        return f"T{t} (ismeretlen)"
    if t == 'R':
        return f"BIRO (ID {cid})"
    return f"T{t} #{m['num']}" if m.get('num') else f"T{t} (ID {cid})"


def pontozo(events):
    # játékosonkénti statisztika az eseményekből (RA = dobáskísérlet, BE = sikeres dobás)
    cols = ['PONT', 'RA', 'BE', '2RA', '2BE', '3RA', '3BE', 'GOLPASSZ', 'PASSZ', 'SZERZES', 'ELADAS', 'LEP_T', 'LEP_V']
    st = defaultdict(lambda: Counter())
    for e in events:
        c = e['cid']
        if e['tipus'] == 'DOBAS':
            h = '3' if e['harom'] else '2'
            st[c]['RA'] += 1
            st[c][h + 'RA'] += 1
            if e['sikeres']:
                st[c]['BE'] += 1
                st[c][h + 'BE'] += 1
                st[c]['PONT'] += e['pont']
        elif e['tipus'] == 'GOLPASSZ':
            st[c]['GOLPASSZ'] += 1
        elif e['tipus'] == 'PASSZ':
            st[c]['PASSZ'] += 1
        elif e['tipus'] == 'LABDASZERZES':
            st[c]['SZERZES'] += 1
        elif e['tipus'] == 'LABDAELADAS':
            st[c]['ELADAS'] += 1
        elif e['tipus'] == 'LEPATTANO':
            st[c]['LEP_T' if e['tamado'] else 'LEP_V'] += 1
    return cols, st


def kiir(run_dir, data, events, log=print):
    meta = data['players']
    cols, st = pontozo(events)
    lines = ["STATISZTIKA"]
    hdr = f"  {'Játékos':<18}" + "".join(f"{c:>9}" for c in cols)
    for team in (0, 1):
        lines.append(f"\nCsapat T{team}")
        lines.append(hdr)
        tot = Counter()
        for cid in sorted(meta, key=lambda c: (meta[c].get('num') is None, str(meta[c].get('num')), c)):
            if meta[cid].get('team') != team or cid not in st:
                continue
            row = st[cid]
            tot.update(row)
            lines.append(f"  {jatekos_nev(meta, cid):<18}" + "".join(f"{int(row[c]):>9}" for c in cols))
        lines.append(f"  {'ÖSSZESEN':<18}" + "".join(f"{int(tot[c]):>9}" for c in cols))
    lines.append("\nEsemények:")
    for e in events:
        lines.append("  " + leir(e, meta))
    txt = "\n".join(lines)
    log(txt)
    with open(os.path.join(run_dir, 'statisztika.txt'), 'w', encoding='utf-8') as f:
        f.write(txt + "\n")
    try:
        dobasterkep(os.path.join(run_dir, 'dobasterkep.png'), events, meta)
    except Exception as ex:
        log(f"  [FIGYELEM] dobástérkép hiba: {ex}")


def leir(e, meta):
    t = f"{e['t']:6.2f} mp (kocka {e['f']:>5})  "
    who = jatekos_nev(meta, e['cid']) if e['cid'] else '?'
    oth = jatekos_nev(meta, e['masik']) if e.get('masik') else '?'
    k = e['tipus']
    if k == 'DOBAS':
        s = f"{'KOSÁR' if e['sikeres'] else 'KIHAGYOTT DOBÁS'}: {who}  " + \
            ("(? pontos, ismeretlen helyről)" if e.get('pos') is None and e['tav_m'] is None and
             meta.get(e['cid'], {}).get('ismeretlen') else
             f"({'3' if e['harom'] else '2'} pontos, {e['tav_m'] if e['tav_m'] is not None else '?'} m)")
        if e.get('golpassz'):
            s += f"  gólpassz: {jatekos_nev(meta, e['golpassz'])}"
        return t + s
    if k == 'GOLPASSZ':
        return t + f"GÓLPASSZ: {who} -> {oth}"
    if k == 'PASSZ':
        return t + f"passz: {who} -> {oth}"
    if k == 'LABDAELADAS':
        return t + f"LABDAELADÁS: {who} (a labdát {oth} kapta meg)"
    if k == 'LABDASZERZES':
        return t + f"LABDASZERZÉS: {who} (tőle: {oth})"
    if k == 'LEPATTANO':
        return t + f"{'TÁMADÓ' if e['tamado'] else 'VÉDŐ'} LEPATTANÓ: {who}"
    return t + k


def felirat(e, meta):
    who = jatekos_nev(meta, e['cid']) if e['cid'] else '?'
    oth = jatekos_nev(meta, e['masik']) if e.get('masik') else '?'
    k = e['tipus']
    if k == 'DOBAS':
        s = f"{'KOSAR' if e['sikeres'] else 'DOBAS (kimarad)'} {who} {'3' if e['harom'] else '2'}P"
        if e.get('golpassz'):
            s += f"  golpassz: {jatekos_nev(meta, e['golpassz'])}"
        return s, ((0, 220, 0) if e['sikeres'] else (0, 0, 255))
    if k == 'GOLPASSZ':
        return f"GOLPASSZ {who} -> {oth}", (0, 220, 255)
    if k == 'PASSZ':
        return f"passz {who} -> {oth}", (255, 255, 255)
    if k == 'LABDAELADAS':
        return f"LABDAELADAS {who}", (0, 0, 255)
    if k == 'LABDASZERZES':
        return f"LABDASZERZES {who}", (0, 255, 0)
    if k == 'LEPATTANO':
        return f"{'TAMADO' if e['tamado'] else 'VEDO'} LEPATTANO {who}", (255, 200, 0)
    return k, (255, 255, 255)


def esemeny_rajz(frame, i, events, meta, fps):
    # A videóra: az utolsó néhány (esemeny_mutat_mp-nél frissebb) esemény felirata a kép bal alsó részén.
    show = [e for e in events if 0 <= i - e.get('i_show', e['i']) <= int(esemeny_mutat_mp * fps)][-3:]
    h = frame.shape[0]
    for k, e in enumerate(reversed(show)):
        txt, col = felirat(e, meta)
        y = h - 30 - 34 * k
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(frame, (10, y - th - 10), (24 + tw, y + 8), (0, 0, 0), -1)
        cv2.putText(frame, txt, (17, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)


def dobasterkep(path, events, meta, scale=0.4):
    ww, hom = int(palya_hossz * scale) + 40, int(palya_szel * scale) + 40
    img = np.full((hom, ww, 3), (60, 110, 160), np.uint8)
    try:
        palya_beall(palya_tipus)                    # a vonalak a dobások pályájához (nem a modul alapértékéhez)
        vonalak_ = palya_vonalak
    except Exception:
        vonalak_ = []

    def px(p):
        return int(20 + p[0] * scale), int(20 + p[1] * scale)

    for pts, closed, _, _ in vonalak_:
        cv2.polylines(img, [np.array([px(p) for p in pts], np.int32)], closed, (255, 255, 255), 2, cv2.LINE_AA)
    for e in events:
        if e['tipus'] != 'DOBAS' or e.get('pos') is None:
            continue
        c = px(e['pos'])
        if e['sikeres']:
            cv2.circle(img, c, 10, (0, 220, 0), 3, cv2.LINE_AA)
        else:
            cv2.drawMarker(img, c, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 20, 3)
        num = meta.get(e['cid'], {}).get('num')
        cv2.putText(img, f"#{num}" if num else f"ID{e['cid']}", (c[0] + 12, c[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(path, img)


# 15. Második menet

# 15.1 Beállítások
hom_simit_mp = 0.50                # a homográfia időbeli simítási ablaka (mp)

szam_tiszta_min_biz = 0.5          # "tiszta" szám: az olvasatok összsúlya legalább ennyi (egyetlen 0,5-ös olvasat)

# létszám-korlát: egyszerre legfeljebb 5 játékos csapatonként és 3 bíró; a felesleges lánc nem játékos
csapat_korlat_n = 5
biro_korlat_n = 3
biro_korlat_szel_cm = 150.0        # bírónál az erősebb, aki a pályán (+ ennyi sávban a vonalak mellett) mozog
csapat_korlat_resz = 0.5           # a lánc látott kockáinak legalább ekkora részén ő a felesleges: kikerül a csapatból,
csapat_korlat_labda_mp = 0.3       # ... kivéve, ha legalább ennyi ideig nála volt a labda
kitolt_max_mp = 1.5                # egy játékos ennél rövidebb kiesését kitöltjük (szaggatott, vékony doboz)
kapu_seb_cms = 900.0               # két megfigyelés között ennél gyorsabb elmozdulás nem lehet ...
kapu_raadas_cm = 60.0              # ... (+ ennyi tűrés): talppont-hiba, eldobjuk és interpoláljuk,
kapu_ujra_mp = 0.4                 # ... kivéve, ha ennyi ideig következetesen az új helyen van
kf_meres_cm = 45.0                 # a talppont-mérés szórása (cm)
kf_gyorsulas = 600.0               # a gyorsulás szórása (cm/s^2)
kf_ujrainit_n = 3                  # Kálmán-újraindítás ennyi egymást követő eldobott mérés után,
kf_ujrainit_seb_cms = 3600.0    # ... ha ezek egymáshoz képest legfeljebb ennyi cm/s-mal mozdulnak
kf_kapu_szigma = 4.0               # ennél (szórásban mérve) messzebbi mérés kiugró
doboz_simit_mp = 0.15              # doboz-simítás (mp), csak a remegés ellen

# birtoklás megtartása: ha a labda "senkié", de az előző birtokló doboza (ráhagyással) tartalmazza, nála marad
birt_tart_szel = 0.15              # a doboz kitágítása a magassága ennyiszeresével (kéz, pattanó labda)
birt_tart_szunet_mp = 0.4          # ennél rövidebb kiesés után, ha a labda visszatér hozzá, végig nála volt
minipalya_szel = 280


# 15.2 Segédfüggvények
def paratlan(n, lo=3):
    n = max(lo, int(round(n)))
    return n if n % 2 == 1 else n + 1


def simit(y, win, poly=2):
    # Savitzky-Golay simítás (rövid sorozatnál változatlan).
    y = np.asarray(y, np.float64)
    n = len(y)
    if n < 5:
        return y.copy()
    win = paratlan(min(win, n if n % 2 == 1 else n - 1))
    if win < 5:
        return y.copy()
    return savgol_filter(y, win, min(poly, win - 2), mode='interp')


def szakaszok(mask):
    # igaz értékek összefüggő szakaszai: [(eleje, vége_kizárólagos),...]
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


# 15.3 Homográfia simítása (1. lépés)
def hom_regi(frames, fps):
    # a homográfiamátrix elemeit (h0..h7, h8=1-re normalizálva) simítjuk időben az összefüggő szakaszokon
    # (Savitzky-Golay, hom_simit_mp ablak, másodfokú). Visszaad: lista (képkockánként simított H vagy None).
    n = len(frames)
    m_ = np.full((n, 8), np.nan)
    for i, fr in enumerate(frames):
        hom = fr.get('H')
        if hom is None:
            continue
        arr = np.asarray(hom, np.float64)
        if arr.shape != (3, 3) or not np.all(np.isfinite(arr)) or abs(arr[2, 2]) < 1e-12:
            continue
        normed = arr / arr[2, 2]
        m_[i] = normed.ravel()[:8]
    have = ~np.isnan(m_[:, 0])
    out = [None] * n
    win = int(hom_simit_mp * fps)
    for a, b in szakaszok(have):                   # összefüggő pályás szakaszonként Savitzky-Golay
        block = m_[a:b].copy()
        for j in range(8):
            block[:, j] = simit(block[:, j], win)
        for k in range(a, b):
            h_sm = np.array([
                [block[k - a, 0], block[k - a, 1], block[k - a, 2]],
                [block[k - a, 3], block[k - a, 4], block[k - a, 5]],
                [block[k - a, 6], block[k - a, 7], 1.0],
            ], dtype=np.float64)
            if np.all(np.isfinite(h_sm)) and abs(h_sm[2, 2]) > 1e-12:
                out[k] = h_sm / h_sm[2, 2]
            else:
                out[k] = frames[k].get('H')
    return out


# 15.4 Simítás, kitöltés (5. lépés)


def rts_simit(y, fps):
    # állandó-sebesség Kálmán-szűrő + RTS simítás egy koordinátára (NaN = nincs mérés, a kiugró kimarad). Ha
    # kf_ujrainit_n egymással összhangban lévő mérést eldob (túl magabiztos lett), a sort kettévágjuk, külön
    # simítjuk, a rést lineárisan kötjük.
    n = len(y)
    dt = 1.0 / float(fps)
    fm = np.array([[1.0, dt], [0.0, 1.0]])
    q = kf_gyorsulas ** 2
    q_ = q * np.array([[dt ** 4 / 4.0, dt ** 3 / 2.0], [dt ** 3 / 2.0, dt ** 2]])
    r = kf_meres_cm ** 2
    xs = np.zeros((n, 2)); ps = np.zeros((n, 2, 2)); xp = np.zeros((n, 2)); pp_ = np.zeros((n, 2, 2))
    if np.isnan(y).all():
        return y.copy()
    k0 = int(np.argmax(~np.isnan(y)))
    x = np.array([y[k0], 0.0]); pm = np.diag([r, 400.0 ** 2])
    rej = []                                               # az egymást követő eldobott mérések (indexek)
    last_acc = k0
    for k in range(n):
        if k > 0:
            x = fm @ x
            pm = fm @ pm @ fm.T + q_
        xp[k], pp_[k] = x, pm
        if not np.isnan(y[k]) and k >= k0:
            s = pm[0, 0] + r
            innov = y[k] - x[0]
            if innov * innov <= (kf_kapu_szigma ** 2) * s:
                ossz = pm[:, 0] / s
                x = x + ossz * innov
                pm = pm - np.outer(ossz, pm[0, :])
                rej = []
                last_acc = k
            else:
                if rej and abs(y[k] - y[rej[-1]]) > kf_ujrainit_kocka_cm * max(1, k - rej[-1]):
                    rej = []                               # a kiugrók egymással sincsenek összhangban: valódi kiugrás
                rej.append(k)
                if len(rej) >= kf_ujrainit_n:
                    m = rej[0]
                    out = np.full(n, np.nan)
                    out[:m] = rts_simit(y[:m].copy(), fps)
                    out[m:] = rts_simit(y[m:].copy(), fps)
                    if m - last_acc > 1:                   # a szünet: lineáris átmenet a két darab között
                        a_, b_ = out[last_acc], out[m]
                        for j in range(last_acc + 1, m):
                            out[j] = a_ + (b_ - a_) * (j - last_acc) / float(m - last_acc)
                    return out
        xs[k], ps[k] = x, pm
    for k in range(n - 2, -1, -1):                       # RTS visszafelé
        c_ = ps[k] @ fm.T @ np.linalg.inv(pp_[k + 1])
        xs[k] = xs[k] + c_ @ (xs[k + 1] - xp[k + 1])
        ps[k] = ps[k] + c_ @ (ps[k + 1] - pp_[k + 1]) @ c_.T
    return xs[:, 0]


def seb_kapu(p_, fps):
    # pályapozíció-sor: csak az a mérés fogadható el, ami az utolsó elfogadotthoz képest belefér a kapu_seb_cms
    # sebességbe (a többi NaN), hacsak legalább kapu_ujra_mp ideig következetesen az új helyen van
    idx = np.where(~np.isnan(p_[:, 0]))[0]
    if len(idx) < 3:
        return
    resync = max(2, int(kapu_ujra_mp * fps))
    last = idx[0]
    pend = []
    for k in idx[1:]:
        dt = (k - last) / float(fps)
        if np.hypot(*(p_[k] - p_[last])) <= kapu_seb_cms * dt + kapu_raadas_cm:
            for q in pend:
                p_[q] = np.nan
            pend = []
            last = k
            continue
        if pend:
            dq = (k - pend[-1]) / float(fps)
            if np.hypot(*(p_[k] - p_[pend[-1]])) > kapu_seb_cms * dq + kapu_raadas_cm:
                for q in pend:                      # a függő sor sem összefüggő: eldobjuk, újrakezdjük
                    p_[q] = np.nan
                pend = []
        pend.append(k)
        if pend[-1] - pend[0] >= resync:            # tartósan az új helyen: ez a valós, átállunk
            last = pend[-1]
            pend = []
    for q in pend:
        p_[q] = np.nan


def birtok_tart(frames, tracks, raw, fps):
    # az első menet kockánkénti birtoklójának folytonossá tétele: 1) ha a labda senkié, de az előző birtokló
    # (kitágított) dobozában van, nála marad; 2) rövid kiesés után, ha visszatér hozzá, a kiesés is az övé. Új
    # birtoklót nem talál ki.
    n = len(frames)
    out = list(raw)

    def reach(cid, i):
        t = tracks.get(cid, {}).get(i)
        b = frames[i].get('ball')
        if t is None or b is None:
            return None                              # nem eldönthető (nincs doboz vagy labda)
        x1, y1, x2, y2 = t[0]
        m = birt_tart_szel * (y2 - y1)
        return (x1 - m) <= b[0] <= (x2 + m) and (y1 - m) <= b[1] <= (y2 + m)

    gap_max = max(1, int(round(birt_tart_szunet_mp * fps)))

    def returns_to(cid, j):
        # j-től legfeljebb gap_max kockán belül visszakerül-e a labda cid-hez (közben senki másé): az első ilyen
        # kocka, vagy None
        budget, k = gap_max, j
        while k < n:
            if raw[k] is not None and raw[k] != cid:
                return None                          # másé lett: nem tér vissza
            if reach(cid, k):
                return k
            budget -= 1
            if budget < 0:
                return None
            k += 1
        return None

    cur, i = None, 0
    while i < n:
        r = raw[i]
        if r is not None and r != cur:
            cur = r
        elif r is None and cur is not None:
            if reach(cur, i):
                out[i] = cur
            else:
                k = returns_to(cur, i)               # pattanás / takarás: rövid kiesés, ha visszatér, nála marad
                if k is None:
                    cur = None
                else:
                    for q in range(i, k):
                        out[q] = cur
                    i = k
                    continue
        i += 1
    return out


def lanc_palyak(chain, fps):
    # képkockánként: {index: (doboz, pozíció, kitöltött?)}; a rövid réseket kitöltjük (folytonos doboz).
    rec = {}
    for s in chain.segs:
        for i, p, b in zip(s.idx, s.pos, s.box):
            if i not in rec or (rec[i][1] is None and p is not None):
                rec[i] = (b, p)
    idx = sorted(rec)
    if not idx:
        return {}
    fill_max = int(kitolt_max_mp * fps)
    # folytonos szakaszok (a rövid réseket kitöltjük)
    blocks, s = [], idx[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a > fill_max + 1:
            blocks.append((s, a))
            s = b
    blocks.append((s, idx[-1]))
    out = {}
    for a, b in blocks:
        t_ = np.arange(a, b + 1)
        known = np.array([t in rec for t in t_])
        mb = np.array([rec[t][0] if t in rec else (np.nan,) * 4 for t in t_], np.float64)
        p_ = np.array([rec[t][1] if (t in rec and rec[t][1] is not None) else (np.nan, np.nan) for t in t_], np.float64)
        for j in range(4):
            ok = ~np.isnan(mb[:, j])
            mb[:, j] = np.interp(t_, t_[ok], mb[ok, j])
            mb[:, j] = simit(mb[:, j], doboz_simit_mp * fps)
        seb_kapu(p_, fps)                               # fizikailag lehetetlen ugrások kiszűrése
        okp = ~np.isnan(p_[:, 0])
        if okp.sum() >= 2:
            for j in range(2):
                p_[:, j] = rts_simit(p_[:, j], fps)      # fizikai mozgásmodell (hely + sebesség)
            # a pozíció-nélküli szél (eleje/vége) ne extrapoláljon
            first, last = np.argmax(okp), len(okp) - 1 - np.argmax(okp[::-1])
            p_[:first] = np.nan
            p_[last + 1:] = np.nan
        elif okp.sum() == 1:
            p_[:] = p_[okp][0]
        for k, t in enumerate(t_):
            pos = None if np.isnan(p_[k, 0]) else (float(p_[k, 0]), float(p_[k, 1]))
            out[int(t)] = (tuple(int(round(v)) for v in mb[k]), pos, not known[k])
    return out


def masodik_menet_beall(fps):
    # A második menet másodpercben megadott beállításai képkockában, a videó fps-éből.
    global kf_ujrainit_kocka_cm
    g = globals()
    for nm in ('csapat_ablak', 'csapat_min_futas', 'min_szeg', 'vagas_szunet', 'atfed_tur', 'birt_doboz_becs_max'):
        g[nm] = max(1, int(round(g[nm + '_mp'] * fps)))
    g['csapat_ablak'] |= 1                            # páratlan ablak (középre igazított szavazás)
    kf_ujrainit_kocka_cm = kf_ujrainit_seb_cms / float(fps)   # cm / kocka


# 15.5 Kirajzolás (6. lépés)
def palya_rajz(frame, hom):
    for pts, closed, color, th in palya_vonalak:
        q = vetit(hom, pts)
        if np.all(np.isfinite(q)) and np.abs(q).max() < 5e4:
            cv2.polylines(frame, [q.astype(np.int32)], closed, color, th, cv2.LINE_AA)


def alapvonal_jobbra(hom):
    p = vetit(hom, [[0.0, gyuru_y], [palya_fel, gyuru_y]])
    return bool(p[0][0] > p[1][0])


def minipalya(frame, items, colors, flip_x, possessor=None):
    fh, fw = frame.shape[:2]
    mw = minipalya_szel
    sx = mw / palya_hossz
    mh = int(round(palya_szel * sx))
    pad = 8
    x0, y0 = fw - mw - 2 * pad - 10, 10
    x1, y1 = x0 + mw + 2 * pad, y0 + mh + 2 * pad
    if x0 < 0 or y1 > fh:
        return
    roi = frame[y0:y1, x0:x1]
    roi[:] = (roi * 0.35).astype(np.uint8)

    def to_px(pts):
        arr = np.array(pts, dtype=np.float32)
        ax = (palya_hossz - arr[:, 0]) if flip_x else arr[:, 0]
        return np.stack([x0 + pad + ax * sx, y0 + pad + arr[:, 1] * sx], axis=1).astype(np.int32)

    for pts, closed, color, _ in palya_vonalak:
        cv2.polylines(frame, [to_px(pts)], closed, color, 1, cv2.LINE_AA)
    for it in items:
        pos = it['pos']
        if pos is None or not (-100 <= pos[0] <= palya_hossz + 100) or not (-100 <= pos[1] <= palya_szel + 100):
            continue
        cx, cy = to_px([pos])[0]
        cx, cy = int(np.clip(cx, x0, x1)), int(np.clip(cy, y0, y1))
        col = (0, 255, 0) if it['team'] == 'R' else colors.get(it['team'], (128, 128, 128))
        cv2.circle(frame, (cx, cy), 5, col, -1 if not it['interp'] else 1)
        cv2.circle(frame, (cx, cy), 5, (255, 255, 255), 1)
        if it['num']:
            org = (cx + 10, cy + 4)
            cv2.putText(frame, str(it['num']), org, cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, str(it['num']), org, cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
        if possessor is not None and it['cid'] == possessor:
            cv2.circle(frame, (cx, cy), 8, (0, 165, 255), 2)


def szaggatott(img, p1, p2, color, th=1, dash=8):
    x1, y1 = p1
    x2, y2 = p2
    for xa, ya, xb, yb in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        l_ = max(1, int(np.hypot(xb - xa, yb - ya)))
        for s in range(0, l_, 2 * dash):
            e = min(l_, s + dash)
            cv2.line(img, (int(xa + (xb - xa) * s / l_), int(ya + (yb - ya) * s / l_)),
                     (int(xa + (xb - xa) * e / l_), int(ya + (yb - ya) * e / l_)), color, th)


# 15.6 Fő függvény

def tiszta_szamok(chains, roster):
    # szám nélküli lánc, amelynek minden olvasata ugyanaz a keretbeli szám, és az összsúly legalább
    # szam_tiszta_min_biz: megkapja, ha a csapatban nincs vele időben átfedő, ugyanilyen számú játékos
    # (két jelölt közül az erősebb nyer)
    cands = []
    for c in chains:
        if c.team not in (0, 1) or c.num is not None:
            continue
        ev = defaultdict(float)
        for x in c.segs:
            for n, e in (getattr(x, 'num_ev', None) or {}).items():
                if e > 0:
                    ev[n] += e
        # a csonka / "1"-es olvasatok súlyozása után
        ee = hatas_biz(ev)
        if not ee:
            continue
        n, e = max(ee.items(), key=lambda kv: kv[1])
        if e < szam_foleny * (sum(ee.values()) - e):
            continue
        ros = set(roster.get(c.team, ()))
        if ros and n not in ros:
            continue
        if e >= szam_tiszta_min_biz:
            cands.append((e, c, n))
    cands.sort(key=lambda t: -t[0])
    for e, c, n in cands:
        clash = [o for o in chains if o is not c and o.team == c.team and o.num == n
                 and len(set(o.frames) & set(c.frames)) > atfed_tur]
        if clash:
            continue
        # ha egy egyidejű csapattárson legalább ennyi bizonyíték van ugyanerre a számra, nem ez az egyetlen jelölt
        rival = False
        for o in chains:
            if o is c or o.team != c.team or len(set(o.frames) & set(c.frames)) <= atfed_tur:
                continue
            eo = sum((getattr(x, 'num_ev', None) or {}).get(n, 0.0) for x in o.segs)
            if o.num is not None and len(o.num) == 2 and n in o.num and o.num != n:
                eo = 0.0          # a már azonosított 10-es "0" olvasatai csonkák, nem egy másik #0 nyomai
            if eo >= e:
                rival = True
                break
        if rival:
            continue
        c.num = n
        for x in c.segs:
            x.num = n


def csapat_korlat(chains, frames, fps):
    # létszám-korlát: kockánként csapatonként legfeljebb csapat_korlat_n, bíróból biro_korlat_n lánc; a
    # leggyengébbek feleslegesek (erősség: van szám > nincs, utána a hosszabb; bírónál a pályán mozgó). Ami a
    # jelenléte csapat_korlat_resz részén felesleges, kikerül, vagy ha
    # az első menetben bíró volt, a bíróhoz kerül. Olvasott számú és labdát vivő láncot nem veszünk ki.
    fill = int(kitolt_max_mp * fps)
    protected = set()
    caps = {0: csapat_korlat_n, 1: csapat_korlat_n, 'R': biro_korlat_n}
    m = biro_korlat_szel_cm

    def present(c):
        # a látott kockák + a rövid (a videón kitöltött, kitolt_max_mp-nél rövidebb) kiesések: ennyi ideig "ott van"
        fs = sorted(c.frames)
        out = set(fs)
        for a, b in zip(fs, fs[1:]):
            if b - a <= fill:
                out.update(range(a + 1, b))
        return out

    def on_court(c):
        pp = [p for s in c.segs for p in s.pos if p is not None]
        if not pp:
            return 0
        ins = sum(1 for x, y in pp if -m <= x <= palya_hossz + m and -m <= y <= palya_szel + m)
        return 1 if ins >= 0.5 * len(pp) else 0

    def strength(c):
        if c.team == 'R':
            return (on_court(c), len(c.frames))
        return (0 if c.num is None else 1, len(c.frames))

    poss = [fr.get('poss_id') for fr in frames]
    ball_min = csapat_korlat_labda_mp * fps
    while True:
        by_frame = defaultdict(list)
        pres = {id(c): present(c) for c in chains if c.team in caps}
        for c in chains:
            if c.team in caps:
                for i in pres[id(c)]:
                    by_frame[(i, c.team)].append(c)
        st_memo = {id(c): strength(c) for c in chains if c.team in caps}
        excess = Counter()
        for (i, team), cs in by_frame.items():
            if len(cs) > caps[team]:
                for c in sorted(cs, key=lambda x: st_memo[id(x)])[:len(cs) - caps[team]]:
                    excess[id(c)] += 1
        worst = None
        for c in chains:
            if c.team not in caps or c.num is not None:
                continue
            if id(c) in protected or not excess.get(id(c), 0):
                continue
            nb = sum(1 for s in c.segs for i in s.idx if i < len(poss) and poss[i] == s.old_id)
            if nb >= ball_min:
                protected.add(id(c))                   # labdát vivő ember: játékos (a hiba máshol van)
                continue
            fr = excess[id(c)] / float(max(1, len(pres[id(c)])))
            if fr >= csapat_korlat_resz and (worst is None or fr > worst[0]):
                worst = (fr, c)
        if worst is None:
            return chains
        fr, c = worst
        olds = {s.old_id for s in c.segs}
        host = None
        if c.team != 'R':
            for r in chains:
                if r is not c and r.team == 'R' and olds & {s.old_id for s in r.segs} and \
                        r.atfed(c) <= atfed_tur and lanc_hiheto(r, c, fps):
                    host = r
                    break
        if host is not None:
            for s in c.segs:
                s.team = 'R'
                s.num = None
            host.beolvaszt(c)
            host.num = None
        chains = [x for x in chains if x is not c]

def szam_cimke(c):
    return f"#{c.num}" if c.num else ''


def masodik_menet(run_dir, l_, log=print):
    # a második menet: l_ az első menet adatai (menet1), a kimenet a run_dir-be kerül
    palya_beall(l_.get('court_type', 'nba'))
    frames = l_['frames']
    fps = float(l_.get('fps') or 60.0)
    size = tuple(l_['size'])
    colors = {int(k): tuple(int(c) for c in v) for k, v in l_['team_colors'].items()}
    roster = {int(k): set(v) for k, v in l_.get('roster', {}).items()}
    global aktiv_keret
    aktiv_keret = set().union(*roster.values()) if roster else set()
    log("2. menet: simítás és azonosítás...")

    homok = hom_regi(frames, fps)

    masodik_menet_beall(fps)
    segs = darabok(frames, homok, roster)
    chains = lancok(segs, fps)
    tiszta_szamok(chains, roster)
    chains = csapat_korlat(chains, frames, fps)

    # végső azonosítók: első megjelenés szerint
    chains.sort(key=lambda c: c.start)
    tracks = {}
    for k, c in enumerate(chains, start=1):
        c.cid = k
        tracks[k] = lanc_palyak(c, fps)

    # régi ID + képkocka -> új lánc (a labdabirtokláshoz)
    old2new = {}
    for c in chains:
        for s in c.segs:
            for i in s.idx:
                old2new[(s.old_id, i)] = c.cid

    # a végleges, képkockánkénti adatok + statisztika
    events, stat_meta, spell_poss = [], {}, {}
    try:
        data2 = {'fps': fps, 'video': l_['video'], 'start': l_.get('start', 0), 'court_type': palya_tipus,
                 'players': {c.cid: {'team': c.team, 'num': c.num}
                             for c in chains}, 'frames': []}
        per_frame = defaultdict(list)
        for c in chains:
            for i, (box, pos, interp) in tracks[c.cid].items():
                per_frame[i].append({'cid': c.cid, 'team': c.team, 'num': c.num, 'box': box, 'pos': pos,
                                     'interp': interp})
        raw_poss = [old2new.get((fr.get('poss_id'), i)) for i, fr in enumerate(frames)]   # első menetes birtokló -> végleges
        poss = birtok_tart(frames, tracks, raw_poss, fps)
        for i, fr in enumerate(frames):
            bd = fr.get('ball_draw') or {}
            data2['frames'].append({'f': fr['f'], 'players': per_frame.get(i, []), 'ball': fr.get('ball'),
                                    'objs': [(o[0], o[1]) for o in bd.get('objs', [])],
                                    'poss': poss[i],
                                    'poss_fill': poss[i] != raw_poss[i]})   # kitöltött / felülírt kocka
        events, _spells = szamol(data2)
        stat_meta = data2['players']
        kiir(run_dir, data2, events, log=log)
        for a_, b_, cid_, _t in _spells:          # a videón is a simított birtoklás látszik (mint a statisztikában)
            for k_ in range(a_, b_ + 1):
                spell_poss[k_] = cid_
    except Exception as e:
        import traceback
        log(f"  [HIBA] statisztika: {e}")
        traceback.print_exc()

    # videó
    video = l_['video']
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        log(f"  [HIBA] A videó nem nyitható meg: {video}")
        return
    if l_.get('start', 0) > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, l_['start'])
    base = os.path.join(run_dir, os.path.splitext(os.path.basename(video))[0] + '_simitott')
    out_path, k = base + '.avi', 2
    while os.path.exists(out_path):             # a korábbi eredményt nem írjuk felül (összehasonlításhoz)
        out_path, k = f"{base}_{k}.avi", k + 1
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'XVID'), fps, size)
    by_frame = defaultdict(list)
    for c in chains:
        for i, v in tracks[c.cid].items():
            by_frame[i].append((c, v))
    for i, fr in enumerate(frames):
        ok, frame = cap.read()
        if not ok:
            break
        hom = homok[i]
        if (hom is not None):
            palya_rajz(frame, hom)
        if fr.get('ball_draw'):
            bd = fr['ball_draw']
            for label, bx, col, th in bd.get('objs', []):
                cv2.rectangle(frame, (bx[0], bx[1]), (bx[2], bx[3]), col, th)
            if bd.get('box') is not None:
                bx = bd['box']
                cv2.rectangle(frame, (bx[0], bx[1]), (bx[2], bx[3]), bd['color'], 2)
                cv2.putText(frame, bd.get('text') or '', (bx[0], bx[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, bd['color'], 1)
        poss_old = fr.get('poss_id')
        poss_new = spell_poss.get(i) if spell_poss else old2new.get((poss_old, i))
        items = []
        for c, (box, pos, interp) in by_frame.get(i, []):
            x1, y1, x2, y2 = box
            col = (0, 255, 0) if c.team == 'R' else colors.get(c.team, (128, 128, 128))
            label = "BIRO" if c.team == 'R' else f"T{c.team}" + (f" {szam_cimke(c)}" if c.num else "")
            label += f" (ID:{c.cid})"
            if interp:
                szaggatott(frame, (x1, y1), (x2, y2), col, 1)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            if poss_new == c.cid:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 3)
                cv2.putText(frame, "LABDA", (x1, y2 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(frame, label, (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(frame, label, (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            items.append({'cid': c.cid, 'team': c.team, 'num': c.num, 'pos': pos, 'interp': interp})
        if hom is not None:
            minipalya(frame, items, colors, alapvonal_jobbra(hom), poss_new)
        cnt = Counter(it['team'] for it in items)
        cv2.rectangle(frame, (10, 10), (340, 62), (0, 0, 0), -1)
        cv2.putText(frame, f"2. menet (simitott)  kocka {fr['f']}", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(frame, f"T0={cnt.get(0, 0)}  T1={cnt.get(1, 0)}  Biro={cnt.get('R', 0)}",
                    (20, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        if events:
            try:
                esemeny_rajz(frame, i, events, stat_meta, fps)
            except Exception:
                pass
        out.write(frame)
    cap.release()
    out.release()


# 16. Főprogram

if __name__ == '__main__':

    argp = argparse.ArgumentParser(description="Kosárlabda elemző pipeline")
    argp.add_argument('--video', default=None, help='a videó útvonala; ha nincs megadva, a program induláskor bekéri '
                                                     '(a két csapat keretével együtt)')
    argp.add_argument('--keret0', default=None, help='a világosabb mezű csapat mezszámai, vesszővel (pl. 3,4,34,5,23)')
    argp.add_argument('--keret1', default=None, help='a sötétebb mezű csapat mezszámai, vesszővel')
    argp.add_argument('--start', type=int, default=0,
                     help='kezdő képkocka (pl. egy vágás utáni első kocka)')
    argp.add_argument('--end', type=int, default=None, help='záró képkocka (kizárólagos)')
    args = argp.parse_args()

    def szamlista(szoveg):
        return [x for x in re.split(r'[,;\s]+', szoveg.strip()) if x]

    def keret_ker(kerdes, alap):
        # a mezszámok bekérése; üres válasz: a beállításokban megadott keret marad
        while True:
            v = szamlista(input(f"{kerdes} (alapból: [{', '.join(alap)}]): "))
            if not v:
                v = list(alap)
            if v and all(x.isdigit() and len(x) <= 2 for x in v):
                return v
            print("  Hibás keret: egy- vagy kétjegyű számokat adj meg, vesszővel vagy szóközzel elválasztva.")

    video = args.video
    if video is None:                                 # interaktív indítás: videó és keret bekérése
        while True:
            video = input(f"A videó helye (alapból: {alap_video}): ").strip().strip('"').strip("'") or alap_video
            if video and not os.path.isfile(video) and os.path.isfile(os.path.join(mappa, video)):
                video = os.path.join(mappa, video)
            if os.path.isfile(video):
                break
            print(f"  Nem találom a videót: {video}")
        k0 = keret_ker("A világosabb mezű csapat mezszámai", keret0)
        k1 = keret_ker("A sötétebb mezű csapat mezszámai", keret1)
    else:
        if not os.path.isfile(video) and os.path.isfile(os.path.join(mappa, video)):
            video = os.path.join(mappa, video)        # relatív út: a program mappájához (a modellek helyéhez) mérve
        k0 = szamlista(args.keret0) if args.keret0 else keret0
        k1 = szamlista(args.keret1) if args.keret1 else keret1
    keret_beall(k0, k1)
    if not keret[0] or not keret[1]:
        sys.exit("Hiba: nincs megadva keret (a két csapat mezszámai).")
    print(f"[INFO] keret: világosabb {sorted(keret[0], key=int)}, sötétebb {sorted(keret[1], key=int)}")
    cap = cv2.VideoCapture(video)

    if not cap.isOpened():
        sys.exit(f"Hiba: Nem található a videó ezen az útvonalon: {video}")
    fps = allapot.fps = int(round(cap.get(cv2.CAP_PROP_FPS))) or 60
    ido_beall(fps)                                    # a másodpercben megadott beállítások képkockában (a színtanulás előtt)

    paletta = auto_szinek(cap, args.start)
    if paletta is None:
        cap.release()
        sys.exit("Hiba: a csapatszínek automatikus felismerése nem sikerült (más --start, vagy ellenőrizd a keretet).")
    allapot.paletta = paletta

    csapat_bgr = {
        0: lab_bgr(paletta[0]['primary']),
        1: lab_bgr(paletta[1]['primary'])
    }

    allapot.lab_sulyok = lab_suly_szamol(paletta)


    kep_szel = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    kep_mag = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Futásmappa: minden indításkor új, sorszámozott debugN mappa (a legnagyobb meglévő + 1)
    def uj_mappa(base_dir, prefix=mappa_elotag):
        pat = re.compile(rf'^{re.escape(prefix)}(\d+)$')
        nums = [int(m.group(1)) for name in os.listdir(base_dir)
                if (m := pat.match(name)) and os.path.isdir(os.path.join(base_dir, name))]
        n = max(nums, default=0) + 1
        while True:                                   # ha közben valami mégis létrehozta, lépünk tovább
            path = os.path.join(base_dir, f"{prefix}{n}")
            try:
                os.makedirs(path)
                return path
            except FileExistsError:
                n += 1


    debug_mappa = uj_mappa(mappa)


    birtoklas = Birtoklas(fps=fps)
    palya_koveto = PalyaKoveto()
    koveto = Koveto()
    allapot.koveto_arg = koveto_beall()

    kocka = allapot.kocka = args.start
    feldolgozott = 0

    elozo_dobozok = []
    menet1 = {'video': os.path.abspath(video), 'start': args.start, 'fps': cap.get(cv2.CAP_PROP_FPS) or fps,
                 'size': (kep_szel, kep_mag), 'team_colors': {k: tuple(int(c) for c in v) for k, v in csapat_bgr.items()},
                 'roster': {0: sorted(keret[0]), 1: sorted(keret[1])},
                 'court_type': palya_tipus,
                 'frames': []}   # [2MENET]

    if args.start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)


    class KockaOlvaso:
        # A videó dekódolása külön szálon, előre (pontosan ugyanazok a képkockák, ugyanabban a sorrendben): amíg a
        # fő ciklus a modellekkel dolgozik, a következő kockák már ki vannak csomagolva.
        def __init__(self, cap, maxsize=16):
            self.cap = cap
            self.q = queue.Queue(maxsize=maxsize)
            self.stop = False
            self.th = threading.Thread(target=self._run, daemon=True)
            self.th.start()

        def _run(self):
            while not self.stop:
                ret, fr = self.cap.read()
                while not self.stop:
                    try:
                        self.q.put((ret, fr), timeout=0.2)
                        break
                    except queue.Full:
                        continue
                if not ret:
                    return

        def read(self):
            return self.q.get()

        def close(self):
            self.stop = True
            self.th.join(timeout=2.0)


    beolvaso = KockaOlvaso(cap)

    print("Feldolgozás elindítva...")
    try:
        while True:
            if args.end is not None and kocka >= args.end:
                break
            ret, frame = beolvaso.read()
            if not ret:
                break

            kocka += 1
            allapot.kocka = kocka
            feldolgozott += 1
            lab_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2Lab)

            # 1. Pálya homográfia frissítése (játékosok kitakarásával!)
            palya_koveto.update(frame, kocka, prev_boxes=elozo_dobozok)

            # 2. Nyers detekciók
            dets = jatekosok(frame, lab_frame, paletta, palya_koveto)

            # Elmentjük a dobozokat a következő képkocka optikai folyamához:
            elozo_dobozok = [d['box'] for d in dets]

            # 3. Pályatérbeli hozzárendelés
            pairs = koveto.parosit(dets, kocka)
            kozos_poz(pairs, kocka)              # a kocka pózaiból: törzszóna, tájolás

            # 4. Mezszám-olvasás (a nyers olvasatok a második menethez)
            mezszam_lepes(frame, pairs, kocka)

            players = koveto.lezar(kocka)

            # 5. Labda- és hálókövetés a tiszta képen
            ball_data = labda_lepes(frame)

            # 6. Labdabirtoklás
            possession_candidates = [p for p in players if p.get('team') in (0, 1)]
            possessor_id = birtoklas.update(ball_data, possession_candidates)

            # [2MENET] a képkocka adatai a második menethez
            _tmap = {t.id: t for t in koveto.mind()}
            menet1['frames'].append({
                'f': kocka,
                'H': None if palya_koveto.hom is None else np.array(palya_koveto.hom, np.float64),
                'players': [{'id': p['id'], 'team': p.get('team'), 'box': tuple(int(v) for v in p['box']),
                             'court_pos': None if p.get('court_pos') is None else (float(p['court_pos'][0]), float(p['court_pos'][1])),
                             # a ebben a kockában olvasott nyers mezszámok (szám, súly) – a 2. menet ezekből azonosít
                             'reads': [(n, float(w)) for (f_, n, w) in getattr(_tmap.get(p['id']), 'recent_reads', ())
                                       if f_ == kocka and n]} for p in players],
                'ball': ball_data,
                'ball_draw': getattr(labda_koveto, 'last_draw', None),
                'poss_id': possessor_id,
            })
            if feldolgozott % 120 == 0:
                print(f"  ... {kocka} képkocka")
    except KeyboardInterrupt:
        print("\n[INFO] Megszakítva, a második menet indul...")

    beolvaso.close()
    cap.release()

    # második menet (az első menet adatai memóriából)
    if menet1['frames']:
        try:
            masodik_menet(debug_mappa, menet1)
        except Exception as e:
            import traceback
            print(f"[HIBA] A második menet nem sikerült: {e}")
            traceback.print_exc()

