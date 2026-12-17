# -*- coding: utf-8 -*-
# =============================================================
# SEBZE GORUNTU SINIFLANDIRMA - SIFIRDAN EGITILEN CNN (tek dosya)
# 15 sinif | Kendi tasarladigim VGG tarzi CNN, hazir agirlik YOK
#
# Dayanak (CS231n slaytlari):
#   Ders 4: tam bagli sinir agi, backpropagation
#   Ders 5: evrisim (3x3 conv), pooling, ReLU
#   Ders 6: normalizasyon katmanlari (BatchNorm), dropout, Kaiming baslatma,
#           VGG mimarisi, data augmentation (yatay cevirme, rastgele kirpma),
#           transfer learning (sadece karsilastirma deneyi olarak),
#           hiperparametre secme adimlari (sf. 89-95)
#   Ders 3: Adam, SGD+momentum, learning rate, L2 (weight decay)
#
# Bolumler (Ders 6 sf. 89-95'teki hiperparametre secme adimlarini izler):
#   BOLUM 0: Veriyi bir kez oku, bellege al
#   BOLUM 1: Kontroller  - adim 1: baslangic kaybi, adim 2: kucuk ornegi ezberletme
#   BOLUM 2: LR aramasi   - adim 3-5: kaba izgara (3 epoch) + ince izgara (8 epoch)
#   BOLUM 3: Tani kosusu  - adim 5-6: uzun egitim (40 epoch), egrilere bakip epoch secimi
#   BOLUM 4: Ana model    - 3 farkli seed, test seti sadece burada, ortalama +- sapma
#   BOLUM 5: Deneyler     - 13 kontrollu deney (sadece train/validation)
#   BOLUM 6: Dis testler  - kopya kontrolu (dHash), bozulma testi, Fruits-360 dis testi
#                           (kayitli model oldugu gibi kullanilir; yeniden egitim yok)
#   BOLUM 7: Genelleme    - slayttaki augmentation + transfer learning adaylari; Fruits-360 ile secim
#   BOLUM 8: Final dis test - hic bakilmamis yeni veri setinde bir kez olcum
#   BOLUM 9: Gelistirme turu - Fruits-360 + Kaggle gelistirme seti; tam donuk govde adaylari
#   BOLUM 10: Final test 2 - Banglades pazar fotograflari (15 sinifin hepsi), bir kez
#   BOLUM 11: Gelistirme turu 3 - final test 2 de gelistirme seti; baska on-egitimli modeller,
#             seed toplulugu ve cok olcekli TTA (hepsi slaytta)
#   BOLUM 12: Final test 3 - Grocery Store (market, 8 sinif) + BanglaVeg (Banglades, 7 sinif), bir kez
#
# KURAL: Test setine egitim bittikten sonra, sadece OLCUM icin bakilir (Bolum 4 ve 6).
# Tum kararlar (LR, epoch sayisi, secilen epoch, mimari) validation ile verilir;
# Bolum 6'nin sonucuna gore hicbir ayar degistirilmez.
# =============================================================
import os, json, time, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ---------- Ayarlar ----------
PROJE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(PROJE_DIR, "data", "Vegetable Images")
IMG       = 128      # giris boyutu (224 yerine 128: hesap maliyeti; D12 deneyi 64'u test eder)
BATCH     = 64       # her adimda 64 goruntu
LR        = 1e-4     # Bolum 2'deki LR aramasiyla secildi (8 epoch'ta en yuksek ve en kararli)
EPOCHS    = 30       # Bolum 3'teki tani kosusuyla secildi: val ~15. epoch'ta %99.5'te
                     # platoya giriyor; 30'dan sonra anlamli kazanc yok.
# Epoch secimi: 30 epoch'un hepsi kosar, VALIDATION dogrulugu en yuksek olan epoch'un
# agirliklari kullanilir (Ders 2 sf. 40: hiperparametre val ile secilir).
# Not: Ilk denemede early stopping (patience=6) kullanildi; seed 0 gecici bir val
# dususunden sonra 14. epoch'ta, plato bolgesine girmeden durdu (en iyi val %99.13).
# Val egrilerinde rekorlar arasi bekleme 12 epoch'a kadar cikabildigi icin kaldirildi.
SEEDS     = [0, 1, 2]
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True   # sadece hiz: GPU en hizli evrisim algoritmasini secer

# Hangi bolumler calissin? (hepsi True = tum proje bastan sona)
CALISTIR = dict(kontroller=True, lr_aramasi=True, tani_kosusu=True,
                ana_model=True, deneyler=True, dis_test=True, genelleme=True, final_dis_test=True,
                gelistirme2=True, final_test_2=True, gelistirme3=True, ft3_on_kontrol=True, final_test_3=True)

print("=" * 70)
print("Kullanilan cihaz:", device)
print("=" * 70)

# =============================================================
# BOLUM 0: VERIYI BIR KEZ OKU, BELLEGE AL
# Her epoch'ta 15.000 JPEG'i diskten tekrar acmak yerine hepsini bir kez
# okuyup 128x128'e kucultuyorum ve ekran kartinin belleginde tutuyorum.
# =============================================================
CACHE = os.path.join(PROJE_DIR, "data", f"onbellek_{IMG}.pt")

def bolumu_oku(ad):
    ds = datasets.ImageFolder(os.path.join(DATA_DIR, ad),
                              transforms.Compose([transforms.Resize((IMG, IMG)),
                                                  transforms.PILToTensor()]))
    X = torch.empty((len(ds), 3, IMG, IMG), dtype=torch.uint8)
    Y = torch.empty(len(ds), dtype=torch.long)
    for i, (x, y) in enumerate(ds):
        X[i], Y[i] = x, y
    return X, Y, ds.classes

if os.path.exists(CACHE):
    veri = torch.load(CACHE)
else:
    print("Goruntuler ilk kez okunuyor (bir kez yapilir, birkac dakika surer)...")
    veri = {}
    for ad in ["train", "validation", "test"]:
        X, Y, classes = bolumu_oku(ad)
        veri[ad] = (X, Y)
        veri["classes"] = classes
    torch.save(veri, CACHE)

classes = veri["classes"]
Xtr, Ytr = [t.to(device) for t in veri["train"]]
Xva, Yva = [t.to(device) for t in veri["validation"]]
Xte, Yte = [t.to(device) for t in veri["test"]]
print(f"Sinif sayisi: {len(classes)}")
print(f"Egitim/Dogrulama/Test: {len(Xtr)} / {len(Xva)} / {len(Xte)}")

# Normalizasyon: ImageNet degerleri degil, KENDI egitim setimin ortalama/std'si
# (sadece train'den hesaplanir; val/test'e ayni degerler uygulanir).
with torch.no_grad():
    toplam = torch.zeros(3, device=device); kare = torch.zeros(3, device=device)
    for k in range(0, len(Xtr), 1000):
        x = Xtr[k:k+1000].float() / 255.
        toplam += x.mean(dim=(0, 2, 3)) * len(x)
        kare   += (x ** 2).mean(dim=(0, 2, 3)) * len(x)
    MEAN = (toplam / len(Xtr)).view(1, 3, 1, 1)
    STD  = (kare / len(Xtr) - MEAN.view(3) ** 2).sqrt().view(1, 3, 1, 1)
print("Egitim seti ortalama (R,G,B):", [round(v, 3) for v in MEAN.flatten().tolist()])
print("Egitim seti std      (R,G,B):", [round(v, 3) for v in STD.flatten().tolist()], "\n")

# ---------- Yardimci fonksiyonlar ----------
def hazirla(xb, boyut=IMG):
    """uint8 goruntu -> normalize edilmis float. Gerekirse boyutu kucult."""
    x = (xb.float() / 255. - MEAN) / STD
    if boyut != IMG:
        x = F.interpolate(x, size=(boyut, boyut), mode="bilinear",
                          antialias=True, align_corners=False)
    return x

def augment(x):
    """Data augmentation (Ders 6 sf. 73-74): yatay cevirme + rastgele kirpma."""
    n = x.size(0)
    cevir = torch.rand(n, device=device) < 0.5                 # %50 ihtimalle aynala
    x = torch.where(cevir[:, None, None, None], x.flip(3), x)
    pad = F.pad(x, (8, 8, 8, 8), mode="reflect")               # kenarlara 8 piksel ekle
    i = torch.randint(0, 17, (n,)); j = torch.randint(0, 17, (n,))
    out = torch.empty_like(x)
    for k in range(n):                                         # her goruntuden rastgele 128x128 kes
        out[k] = pad[k, :, i[k]:i[k] + IMG, j[k]:j[k] + IMG]
    return out

@torch.no_grad()
def degerlendir(model, X, Y, boyut=IMG):
    """Dogruluk (accuracy) ve ortalama kayip (loss) hesaplar. Ogrenme yok."""
    model.eval(); dogru, kayip = 0, 0.0
    for k in range(0, len(X), 500):
        out = model(hazirla(X[k:k+500], boyut)); y = Y[k:k+500]
        kayip += F.cross_entropy(out, y, reduction="sum").item()
        dogru += (out.argmax(1) == y).sum().item()
    return dogru / len(X), kayip / len(X)

@torch.no_grad()
def tahminler(model, X, boyut=IMG):
    model.eval()
    return torch.cat([model(hazirla(X[k:k+500], boyut)).argmax(1)
                      for k in range(0, len(X), 500)])

# ---------- Model: kendi CNN'im (VGG tarzi, Ders 5-6) ----------
def conv_blok(cin, cout, bn=True):
    """[3x3 conv -> BatchNorm -> ReLU] x 2 -> 2x2 MaxPool  (boyut yariya iner)"""
    katman = []
    for a, b in [(cin, cout), (cout, cout)]:
        katman.append(nn.Conv2d(a, b, kernel_size=3, padding=1))
        if bn:
            katman.append(nn.BatchNorm2d(b))
        katman.append(nn.ReLU())
    katman.append(nn.MaxPool2d(2))
    return nn.Sequential(*katman)

class SebzeCNN(nn.Module):
    def __init__(self, kanallar=(32, 64, 128, 256, 256), bn=True, dropout=0.5,
                 boyut=IMG, n_sinif=15):
        super().__init__()
        bloklar, cin = [], 3
        for c in kanallar:
            bloklar.append(conv_blok(cin, c, bn)); cin = c
        self.ozellik = nn.Sequential(*bloklar)
        son = boyut // (2 ** len(kanallar))          # 128 -> 4 (5 blok sonra)
        self.siniflandirici = nn.Sequential(
            nn.Flatten(),                               # 256 x 4 x 4 = 4096 sayi
            nn.Dropout(dropout),                        # Ders 6: p = 0.5
            nn.Linear(cin * son * son, n_sinif))        # 4096 -> 15
        for m in self.modules():                       # Kaiming baslatma (Ders 6)
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
        # Son katman kucuk baslatilir: Bolum 1 / Adim 1 kontrolunde Kaiming ile kayip 4.61,
        # std=0.01 ile 3.11 cikti (beklenen ln(15)=2.71). std=0.001 ile tum sinif skorlari
        # ~0 olur, model her sinifa ~1/15 olasilik verir -> kayip ~2.71.
        son_katman = self.siniflandirici[-1]
        nn.init.normal_(son_katman.weight, std=0.001)

    def forward(self, x):
        return self.siniflandirici(self.ozellik(x))

class MLP(nn.Module):
    """Karsilastirma: evrisim YOK, sadece tam bagli katmanlar (Ders 4)."""
    def __init__(self, boyut=IMG, gizli=512, n_sinif=15):
        super().__init__()
        self.ag = nn.Sequential(nn.Flatten(), nn.Linear(3 * boyut * boyut, gizli),
                                nn.ReLU(), nn.Dropout(0.5), nn.Linear(gizli, n_sinif))
    def forward(self, x):
        return self.ag(x)

class TransferReferans(nn.Module):
    """Karsilastirma: ImageNet'te egitilmis ResNet18, govde donmus, son katman 15 sinif."""
    IM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    IM_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    def __init__(self):
        super().__init__()
        self.ag = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        for p in self.ag.parameters():
            p.requires_grad = False
        self.ag.fc = nn.Linear(self.ag.fc.in_features, 15)
    def forward(self, x):
        x = x * STD + MEAN                                             # kendi normalizasyonumu geri al
        x = (x - self.IM_MEAN.to(x.device)) / self.IM_STD.to(x.device)  # ImageNet normalizasyonu
        return self.ag(x)

def parametre_sayisi(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# ---------- Egitim fonksiyonu (tum modeller ve deneyler bunu kullanir) ----------
def egit(ad, model_fn=SebzeCNN, epochs=EPOCHS, lr=LR, opt="adam", wd=0.0, aug=True,
         seed=0, veri_orani=1.0, boyut=IMG):
    torch.manual_seed(seed)
    model = model_fn().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    if opt == "adam":
        optimizer = torch.optim.Adam(params, lr=lr, weight_decay=wd)
    else:
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
    egitim_idx = torch.arange(len(Xtr), device=device)
    if veri_orani < 1.0:                               # egitim verisinin bir kismi (D10, D11)
        egitim_idx = egitim_idx[torch.randperm(len(Xtr), device=device)[:int(len(Xtr) * veri_orani)]]
    n = len(egitim_idx)
    hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc"]}
    best_val, best_state, best_epoch = 0.0, None, 0
    print(f">>> {ad}  |  egitilen parametre: {parametre_sayisi(model):,}  |  egitim goruntusu: {n}")
    t0 = time.time()
    for ep in range(epochs):
        model.train(); running = 0.0
        perm = egitim_idx[torch.randperm(n, device=device)]   # her epoch veriyi karistir
        for k in range(0, n, BATCH):
            idx = perm[k:k + BATCH]
            x = hazirla(Xtr[idx])
            if aug:
                x = augment(x)
            if boyut != IMG:
                x = F.interpolate(x, size=(boyut, boyut), mode="bilinear",
                                  antialias=True, align_corners=False)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), Ytr[idx])   # ileri gecis + kayip (softmax iceride)
            loss.backward()                              # backpropagation (Ders 4)
            optimizer.step()                             # agirlik guncelleme (Ders 3)
            running += loss.item() * len(idx)
        olcum = egitim_idx[::5]                          # egitimde kullanilan goruntulerin 1/5'i
        tr_acc, _ = degerlendir(model, Xtr[olcum], Ytr[olcum], boyut)
        va_acc, va_loss = degerlendir(model, Xva, Yva, boyut)
        hist["train_loss"].append(running / n); hist["train_acc"].append(tr_acc)
        hist["val_loss"].append(va_loss);       hist["val_acc"].append(va_acc)
        print(f"    epoch {ep+1:2d}/{epochs} | train_loss={running/n:.3f} | train_acc={tr_acc:.3f}"
              f" | val_loss={va_loss:.3f} | val_acc={va_acc:.3f}")
        if va_acc > best_val + 1e-4:                    # en az 1 goruntu daha iyi -> sakla
            best_val, best_epoch = va_acc, ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)                   # en iyi VAL epoch'unun agirliklari
    sure = time.time() - t0
    print(f"    En iyi val_acc={best_val:.4f} (epoch {best_epoch})  |  sure: {sure:.0f} sn\n")
    return model, dict(hist=hist, best_val=best_val, best_epoch=best_epoch,
                       epochs_run=len(hist["val_acc"]), sure=sure,
                       train_acc_best=hist["train_acc"][best_epoch - 1] if best_epoch else None,
                       params=parametre_sayisi(model))

SONUC = {}
SONUC_DOSYA = os.path.join(PROJE_DIR, "sonuclar.json")
if os.path.exists(SONUC_DOSYA):
    SONUC = json.load(open(SONUC_DOSYA, encoding="utf-8"))
def kaydet():
    json.dump(SONUC, open(SONUC_DOSYA, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# =============================================================
# BOLUM 1: KONTROLLER (Ders 6 sf. 89, adim 1 ve 2)
# =============================================================
if CALISTIR["kontroller"]:
    print("#" * 70); print("# BOLUM 1: KONTROLLER"); print("#" * 70)
    # Adim 1: rastgele baslatilmis model her sinifa ~esit olasilik vermeli
    # -> beklenen kayip = -ln(1/15) = ln(15) = 2.708
    torch.manual_seed(0)
    m = SebzeCNN().to(device)
    _, ilk_kayip = degerlendir(m, Xva, Yva)
    print(f"Adim 1 - Baslangic kaybi: {ilk_kayip:.3f}  (beklenen ln(15) = {math.log(15):.3f})")
    # Adim 2: 100 goruntuyu ezberleyebilmeli (ezberleyemiyorsa kodda hata vardir)
    torch.manual_seed(0)
    m = SebzeCNN(dropout=0.0).to(device)
    opt_ = torch.optim.Adam(m.parameters(), lr=1e-3)
    kucuk = torch.arange(0, len(Xtr), 150, device=device)[:100]
    x, y = hazirla(Xtr[kucuk]), Ytr[kucuk]
    for adim in range(1, 201):
        m.train(); opt_.zero_grad()
        l = F.cross_entropy(m(x), y); l.backward(); opt_.step()
        if adim in (1, 50, 100, 200):
            acc, _ = degerlendir(m, Xtr[kucuk], y)
            print(f"Adim 2 - 100 goruntuyu ezberleme | adim {adim:3d} | loss={l.item():.4f} | train_acc={acc:.3f}")
    SONUC["kontroller"] = dict(ilk_kayip=ilk_kayip, beklenen=math.log(15),
                               ezber_son_loss=l.item(), ezber_son_acc=acc)
    kaydet(); print()

# =============================================================
# BOLUM 2: LEARNING RATE ARAMASI (Ders 6 sf. 89-90, adim 3-4)
# Slayttaki onerilen degerler: 1e-1, 1e-2, 1e-3, 1e-4 ; kaba arama ~1-5 epoch
# =============================================================
if CALISTIR["lr_aramasi"]:
    print("#" * 70); print("# BOLUM 2: LEARNING RATE ARAMASI (3 epoch, sadece validation)"); print("#" * 70)
    SONUC["lr_aramasi"] = {}
    for lr in [1e-1, 1e-2, 1e-3, 1e-4]:
        _, r = egit(f"LR = {lr:g}", lr=lr, epochs=3)
        SONUC["lr_aramasi"][f"{lr:g}"] = dict(val_acc=r["hist"]["val_acc"][-1],
                                               train_loss=r["hist"]["train_loss"][-1])
    for k, v in SONUC["lr_aramasi"].items():
        print(f"    LR={k:6s} -> 3. epoch val_acc={v['val_acc']:.3f}  train_loss={v['train_loss']:.3f}")
    # Adim 5: en iyi bolgede izgarayi incelt, daha uzun egit (8 epoch)
    print("\n--- Ince arama: en iyi bolge, 8 epoch ---")
    SONUC["lr_ince"] = {}
    for lr in [1e-3, 3e-4, 1e-4]:
        _, r = egit(f"LR = {lr:g} (ince arama)", lr=lr, epochs=8)
        SONUC["lr_ince"][f"{lr:g}"] = dict(val_acc=r["hist"]["val_acc"], best_val=r["best_val"])
    for k, v in SONUC["lr_ince"].items():
        print(f"    LR={k:6s} -> en iyi val_acc={v['best_val']:.4f} | son 3 epoch: "
              f"{[round(a, 3) for a in v['val_acc'][-3:]]}")
    kaydet(); print()

# =============================================================
# BOLUM 3: TANI KOSUSU (Ders 6 sf. 90-95, adim 5-6)
# Uzun egitim (40 epoch) -> egrilere bakip epoch ust siniri secimi
# =============================================================
if CALISTIR["tani_kosusu"]:
    print("#" * 70); print("# BOLUM 3: TANI KOSUSU (40 epoch)"); print("#" * 70)
    _, r = egit("TANI KOSUSU", epochs=40)
    va = r["hist"]["val_acc"]
    # plato oncesi en uzun duraklama: yeni bir en iyi degere ulasmadan gecen en uzun epoch sayisi
    en_iyi, son_rekor, duraklamalar = 0, 0, []
    for e, v in enumerate(va):
        if v > en_iyi + 1e-4:
            duraklamalar.append(e - son_rekor - 1 if e else 0); en_iyi, son_rekor = v, e
    SONUC["tani"] = dict(hist=r["hist"], best_val=r["best_val"], best_epoch=r["best_epoch"],
                         rekor_arasi_bekleme=duraklamalar)
    print(f"    En iyi val_acc={r['best_val']:.4f} (epoch {r['best_epoch']})")
    print(f"    Yeni rekorlar arasindaki bekleme (epoch): {duraklamalar}")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ep = range(1, len(va) + 1)
    ax[0].plot(ep, r["hist"]["train_loss"], label="train loss"); ax[0].plot(ep, r["hist"]["val_loss"], label="val loss")
    ax[0].set_xlabel("Epoch"); ax[0].set_title("Kayip (loss)"); ax[0].legend()
    ax[1].plot(ep, r["hist"]["train_acc"], label="train acc"); ax[1].plot(ep, va, label="val acc")
    ax[1].set_xlabel("Epoch"); ax[1].set_title("Dogruluk (accuracy)"); ax[1].legend(); ax[1].set_ylim(0.5, 1.0)
    plt.suptitle("Tani kosusu - 40 epoch (epoch sayisi secimi icin)")
    plt.savefig(os.path.join(PROJE_DIR, "tani_kosusu.png"), dpi=120, bbox_inches="tight"); plt.close()
    kaydet(); print()

# =============================================================
# BOLUM 4: ANA MODEL - 3 seed, test seti SADECE burada
# =============================================================
if CALISTIR["ana_model"]:
    print("#" * 70)
    print(f"# BOLUM 4: ANA MODEL (SebzeCNN, sifirdan, {EPOCHS} epoch + en iyi val epoch'u, 3 seed)")
    print("#" * 70)
    SONUC["ana_model"] = {"seeds": {}}
    for s in SEEDS:
        model, r = egit(f"ANA MODEL - seed {s}", seed=s)
        test_acc, test_loss = degerlendir(model, Xte, Yte)     # TEST: egitim bittikten sonra, bir kez
        print(f"    >>> seed {s} TEST DOGRULUGU: {test_acc:.4f} (%{test_acc*100:.2f})\n")
        SONUC["ana_model"]["seeds"][str(s)] = dict(hist=r["hist"], best_val=r["best_val"],
            best_epoch=r["best_epoch"], epochs_run=r["epochs_run"], train_acc_best=r["train_acc_best"],
            test_acc=test_acc, sure=r["sure"], params=r["params"])
        if s == SEEDS[0]:                                       # grafikler ve kayit seed 0 modelinden
            ana_model, ana_r = model, r
    tests = [v["test_acc"] for v in SONUC["ana_model"]["seeds"].values()]
    vals  = [v["best_val"] for v in SONUC["ana_model"]["seeds"].values()]
    SONUC["ana_model"]["test_ort"], SONUC["ana_model"]["test_std"] = float(np.mean(tests)), float(np.std(tests))
    SONUC["ana_model"]["val_ort"],  SONUC["ana_model"]["val_std"]  = float(np.mean(vals)),  float(np.std(vals))
    print(f">>> TEST DOGRULUGU (3 seed): %{np.mean(tests)*100:.2f} +- %{np.std(tests)*100:.2f}"
          f"   | tek tek: {[round(t*100, 2) for t in tests]}")

    # sinif bazinda dogruluk + confusion matrix (seed 0 modeli)
    p = tahminler(ana_model, Xte).cpu().numpy(); y = Yte.cpu().numpy()
    cm = confusion_matrix(y, p)
    print("\n>>> SINIF BAZINDA DOGRULUK (seed 0, test):")
    sinif = {}
    for i, c in enumerate(classes):
        sinif[c] = cm[i, i] / cm[i].sum()
        print(f"    {c:14s}: %{sinif[c]*100:5.1f}  ({cm[i,i]}/{cm[i].sum()})")
    karisma = sorted([(int(cm[i, j]), classes[i], classes[j]) for i in range(15) for j in range(15)
                      if i != j and cm[i, j] > 0], reverse=True)
    print(">>> En cok karisan ciftler (gercek -> tahmin):", karisma[:6])
    SONUC["ana_model"]["sinif_acc"] = {k: float(v) for k, v in sinif.items()}
    SONUC["ana_model"]["karisma"] = karisma
    SONUC["ana_model"]["seed0_test_hata"] = int((p != y).sum())

    h = ana_r["hist"]; ep = range(1, len(h["val_acc"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(ep, h["train_loss"], marker="o", label="train loss"); ax[0].plot(ep, h["val_loss"], marker="s", label="val loss")
    ax[0].set_xlabel("Epoch"); ax[0].set_title("Kayip (loss)"); ax[0].legend()
    ax[1].plot(ep, h["train_acc"], marker="o", label="train acc"); ax[1].plot(ep, h["val_acc"], marker="s", label="val acc")
    ax[1].axvline(ana_r["best_epoch"], color="gray", ls="--", label=f"en iyi epoch ({ana_r['best_epoch']})")
    ax[1].set_xlabel("Epoch"); ax[1].set_title("Dogruluk (accuracy)"); ax[1].legend(); ax[1].set_ylim(0.5, 1.0)
    plt.suptitle("Ana model (SebzeCNN, sifirdan) - egitim sureci, seed 0")
    plt.savefig(os.path.join(PROJE_DIR, "egitim_grafigi.png"), dpi=120, bbox_inches="tight"); plt.close()

    fig, ax = plt.subplots(figsize=(10, 10))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, xticks_rotation=90, colorbar=False)
    plt.title("Confusion Matrix (Test, seed 0)")
    plt.savefig(os.path.join(PROJE_DIR, "confusion_matrix.png"), dpi=120, bbox_inches="tight"); plt.close()
    torch.save(ana_model.state_dict(), os.path.join(PROJE_DIR, "sebze_model.pth"))
    print("Kaydedildi: egitim_grafigi.png, confusion_matrix.png, sebze_model.pth")
    kaydet(); print()

# =============================================================
# BOLUM 5: DENEYLER - her seferinde baseline'dan TEK bir ayar degisir
# Hepsi seed 0, ayni 30 epoch ve en iyi val epoch'u secimi; sadece train/validation.
# =============================================================
if CALISTIR["deneyler"]:
    print("#" * 70); print("# BOLUM 5: DENEYLER (sadece train/validation)"); print("#" * 70)
    deneyler = [
        ("D1 - Baseline (ana model ayarlari)",        {}),
        ("D2 - MLP (evrisim yok, Ders 4)",             dict(model_fn=MLP)),
        ("D3 - Augmentation yok",                      dict(aug=False)),
        ("D4 - Dropout yok",                           dict(model_fn=lambda: SebzeCNN(dropout=0.0))),
        ("D5 - BatchNorm yok",                         dict(model_fn=lambda: SebzeCNN(bn=False))),
        ("D6 - Sig ag (3 blok)",                       dict(model_fn=lambda: SebzeCNN(kanallar=(32, 64, 128)))),
        ("D7 - Dar ag (yari kanal)",                   dict(model_fn=lambda: SebzeCNN(kanallar=(16, 32, 64, 128, 128)))),
        ("D8 - SGD + momentum (lr=1e-2)",              dict(opt="sgd", lr=1e-2)),
        ("D9 - L2 / weight decay (1e-4)",              dict(wd=1e-4)),
        ("D10 - Egitim verisinin %25'i",               dict(veri_orani=0.25)),
        ("D11 - Egitim verisinin %50'si",              dict(veri_orani=0.50)),
        ("D12 - Giris 64x64",                          dict(boyut=64, model_fn=lambda: SebzeCNN(boyut=64))),
        ("D13 - Transfer learning referansi (ResNet18)", dict(model_fn=TransferReferans, lr=1e-3)),
    ]
    SONUC["deneyler"] = {}
    for ad, cfg in deneyler:
        _, r = egit(ad, **cfg)
        SONUC["deneyler"][ad] = dict(best_val=r["best_val"], train_acc_best=r["train_acc_best"],
                                     best_epoch=r["best_epoch"], epochs_run=r["epochs_run"],
                                     sure=r["sure"], params=r["params"],
                                     val_acc=r["hist"]["val_acc"], train_acc=r["hist"]["train_acc"])
        kaydet()

    print("=" * 86)
    print(f"{'DENEY':48s} {'train':>7s} {'val':>7s} {'ep':>4s} {'sure(sn)':>9s} {'param':>11s}")
    print("=" * 86)
    for ad, v in SONUC["deneyler"].items():
        print(f"{ad:48s} {v['train_acc_best']:7.3f} {v['best_val']:7.3f} {v['best_epoch']:4d}"
              f" {v['sure']:9.0f} {v['params']:11,d}")

    adlar = list(SONUC["deneyler"].keys())
    vals = [SONUC["deneyler"][a]["best_val"] for a in adlar]
    plt.figure(figsize=(11, 6))
    plt.barh([a.split(" - ")[0] + " " + a.split(" - ")[1][:28] for a in adlar][::-1], vals[::-1])
    for i, v in enumerate(vals[::-1]):
        plt.text(v + 0.005, i, f"{v:.3f}", va="center")
    plt.xlim(0, 1.08); plt.xlabel("En iyi dogrulama dogrulugu (val accuracy)")
    plt.title("Deney karsilastirmasi (seed 0, sadece validation)")
    plt.savefig(os.path.join(PROJE_DIR, "deney_karsilastirma.png"), dpi=120, bbox_inches="tight"); plt.close()
    print("\nKaydedildi: deney_karsilastirma.png")

# =============================================================
# BOLUM 6: DIS TESTLER VE DAYANIKLILIK
# Bolum 4'te kaydedilen seed 0 modeli (sebze_model.pth) OLDUGU GIBI kullanilir:
# yeniden egitim yok, ayar yok. Bu bolumun sonucuna gore hicbir sey degistirilmez.
#   6a: Kopya goruntu kontrolu (dHash) - test goruntuleri egitim setinde var mi?
#   6b: Bozulma testi - test setine bulaniklik, gurultu, parlaklik, JPEG, donme, gri ton
#   6c: Fruits-360 dis testi - baska kamera ve beyaz arka plan, ortak 10 sinif (sifir-atis)
# =============================================================
if CALISTIR["dis_test"]:
    import torchvision.transforms.functional as TF
    from torchvision.io import encode_jpeg, decode_jpeg
    print("#" * 70); print("# BOLUM 6: DIS TESTLER VE DAYANIKLILIK (yeniden egitim yok)"); print("#" * 70)
    model = SebzeCNN().to(device)
    model.load_state_dict(torch.load(os.path.join(PROJE_DIR, "sebze_model.pth"), map_location=device))
    model.eval()
    SONUC["dis_test"] = {}

    # ---------- 6a: dHash ile kopya goruntu kontrolu ----------
    def dhash(X):
        """Fark hash'i: gri tona cevir, 9x8'e kucult, yan yana pikselleri karsilastir -> 64 bit."""
        g = F.interpolate(X.float().mean(1, keepdim=True), size=(8, 9), mode="area")
        return (g[..., 1:] > g[..., :-1]).flatten(1)
    def en_yakin(A, B):
        """A'daki her goruntu icin B'deki en yakin goruntu: Hamming mesafesi (kac bit farkli) ve sirasi."""
        a, b = A.float(), B.float(); mes, sira = [], []
        for k in range(0, len(a), 1000):
            ayni = a[k:k+1000] @ b.T + (1 - a[k:k+1000]) @ (1 - b).T     # ayni olan bit sayisi
            m = (64 - ayni).min(1); mes.append(m.values); sira.append(m.indices)
        return torch.cat(mes).round().long(), torch.cat(sira)
    Htr = dhash(Xtr)
    d_te, j_te = en_yakin(dhash(Xte), Htr)
    d_va, _ = en_yakin(dhash(Xva), Htr)
    say = lambda d: {f"<={e} bit": int((d <= e).sum()) for e in (0, 2, 5, 10)}
    print(">>> 6a: En yakin egitim goruntusune dHash mesafesi (kac goruntu)")
    print("    test:", say(d_te), "| validation:", say(d_va))
    p_te = tahminler(model, Xte)
    temiz = d_te > 5                                   # 5 bitten fazla fark: egitimde benzeri yok
    acc_tum = (p_te == Yte).float().mean().item()
    acc_temiz = (p_te[temiz] == Yte[temiz]).float().mean().item()
    ayni_sinif = int((Ytr[j_te[~temiz]] == Yte[~temiz]).sum())
    print(f"    Benzer (<=5 bit) test goruntusu: {int((~temiz).sum())}, bunlarin {ayni_sinif}'i egitimdeki esiyle ayni sinif")
    # dHash 64 bitlik kaba bir ozet: ayni arka plan/kompozisyon da yakin cikar. Gercek kopyayi
    # ayirmak icin piksel farkina da bakilir: 32x32'ye kucultulmus goruntuler arasi RMS fark (0-255).
    k_te = F.interpolate(Xte.float(), size=32, mode="area").flatten(1)
    k_tr = F.interpolate(Xtr.float(), size=32, mode="area").flatten(1)
    pm = [torch.cdist(k_te[k:k+500], k_tr).min(1) for k in range(0, len(k_te), 500)]
    rms = torch.cat([m.values for m in pm]) / math.sqrt(32 * 32 * 3); j_px = torch.cat([m.indices for m in pm])
    rms_say = {f"RMS<={e}": int((rms <= e).sum()) for e in (2, 5, 10)}
    kopya = rms <= 5                                   # piksel duzeyinde neredeyse ayni (seri cekim kareleri)
    acc_kopyasiz = (p_te[~kopya] == Yte[~kopya]).float().mean().item()
    print(f"    Piksel farki (RMS, 32x32): {rms_say} | medyan RMS {rms.median().item():.1f}")
    print(f"    Test dogrulugu (seed 0): tum %{acc_tum*100:.2f} | dHash<=5 benzerler cikarilinca %{acc_temiz*100:.2f}"
          f" (n={int(temiz.sum())}) | RMS<=5 kopyalar cikarilinca %{acc_kopyasiz*100:.2f} (n={int((~kopya).sum())})")
    SONUC["dis_test"]["kopya"] = dict(test=say(d_te), val=say(d_va), benzer_ayni_sinif=ayni_sinif,
                                      test_acc=acc_tum, test_acc_temiz=acc_temiz, n_temiz=int(temiz.sum()),
                                      rms=rms_say, rms_medyan=rms.median().item(),
                                      test_acc_kopyasiz=acc_kopyasiz, n_kopyasiz=int((~kopya).sum()))
    sirali = torch.argsort(rms)[:6].tolist()           # piksel olarak en yakin 6 cift: gozle kontrol icin
    fig, ax = plt.subplots(2, 6, figsize=(15, 5.4))
    for c, i in enumerate(sirali):
        j = j_px[i].item()
        ax[0, c].imshow(Xte[i].permute(1, 2, 0).cpu()); ax[0, c].set_title(f"test: {classes[Yte[i]]}\nRMS fark {rms[i].item():.1f}", fontsize=9)
        ax[1, c].imshow(Xtr[j].permute(1, 2, 0).cpu()); ax[1, c].set_title(f"egitim: {classes[Ytr[j]]}", fontsize=9)
    for a in ax.flat: a.axis("off")
    plt.suptitle("Piksel olarak en yakin 6 test-egitim cifti (ust: test, alt: egitim)")
    plt.savefig(os.path.join(PROJE_DIR, "kopya_kontrolu.png"), dpi=110, bbox_inches="tight"); plt.close()

    # ---------- 6b: Bozulma testi (test seti, seed 0 modeli) ----------
    def jpeg(x, q):
        xs = encode_jpeg(list(x.cpu()), quality=q)
        return torch.stack(decode_jpeg(xs)).to(device)
    bozulmalar = [("Orijinal", lambda x: x)]
    bozulmalar += [(f"Bulaniklik (sigma {s})", lambda x, s=s: TF.gaussian_blur(x, 4 * s + 1, s)) for s in (1, 2, 3)]
    bozulmalar += [(f"Gurultu (std {s})", lambda x, s=s: (x.float() + torch.randn(x.shape, device=x.device) * s * 255)
                    .clamp(0, 255).to(torch.uint8)) for s in (0.05, 0.1, 0.2)]
    bozulmalar += [(f"Parlaklik x{f}", lambda x, f=f: TF.adjust_brightness(x, f)) for f in (0.5, 0.7, 1.3, 1.6)]
    bozulmalar += [(f"JPEG kalite {q}", lambda x, q=q: jpeg(x, q)) for q in (30, 10)]
    bozulmalar += [(f"Donme {a} derece", lambda x, a=a: TF.rotate(x, a)) for a in (15, 30)]
    bozulmalar += [("Gri ton (renk yok)", lambda x: TF.rgb_to_grayscale(x, num_output_channels=3))]
    torch.manual_seed(0)
    print("\n>>> 6b: Bozulma testi (test seti, seed 0 modeli)")
    SONUC["dis_test"]["bozulma"] = {}
    for ad, fn in bozulmalar:
        dogru = 0
        for k in range(0, len(Xte), 500):
            dogru += (tahminler(model, fn(Xte[k:k+500])) == Yte[k:k+500]).sum().item()
        SONUC["dis_test"]["bozulma"][ad] = dogru / len(Xte)
        print(f"    {ad:24s}: %{dogru / len(Xte) * 100:5.1f}")
    adlar = list(SONUC["dis_test"]["bozulma"]); vals = [SONUC["dis_test"]["bozulma"][a] for a in adlar]
    plt.figure(figsize=(10, 6.5)); plt.barh(adlar[::-1], vals[::-1])
    for i, v in enumerate(vals[::-1]):
        plt.text(v + 0.005, i, f"%{v*100:.1f}", va="center")
    plt.xlim(0, 1.1); plt.xlabel("Test dogrulugu"); plt.title("Bozulma testi (test seti, seed 0 modeli, yeniden egitim yok)")
    plt.savefig(os.path.join(PROJE_DIR, "bozulma_testi.png"), dpi=120, bbox_inches="tight"); plt.close()

    # ---------- 6c: Fruits-360 dis testi ----------
    # Kaynak: github.com/fruits-360/fruits-360-100x100 (CC BY-SA 4.0), sadece "Test" bolumu.
    # Sebzeler motorla dondurulup webcam ile cekilmis; beyaz arka plan, 100x100 piksel.
    # data/fruits360/<bizim sinif adi>/<Fruits-360 klasoru>__<dosya>.jpg olarak durur. Esleme kurali ve
    # klasor listesi data/fruits360_esleme.json'da; model sonucuna bakmadan yazildi.
    # Model yine 15 sinif arasindan secer: veri setinde olmayan 5 sinifa yapilan tahmin de hata sayilir.
    # Siniflar cok dengesiz (Carrot 50, Tomato 3413) -> genel dogrulugun yaninda sinif-dengeli dogruluk
    # (10 sinifin dogruluklarinin ortalamasi) da raporlanir. Ek olcu: sadece ortak 10 sinif arasindan secim.
    F360_DIR = os.path.join(PROJE_DIR, "data", "fruits360")
    if os.path.isdir(F360_DIR):
        ds = datasets.ImageFolder(F360_DIR, transforms.Compose([transforms.Resize((IMG, IMG)),
                                                                transforms.PILToTensor()]))
        X360 = torch.stack([x for x, _ in ds]).to(device)
        Y360 = torch.tensor([classes.index(ds.classes[i]) for _, i in ds.samples], device=device)
        klasor = [os.path.basename(f).split("__")[0] for f, _ in ds.samples]
        with torch.no_grad():
            skor = torch.cat([model(hazirla(X360[k:k+500])) for k in range(0, len(X360), 500)])
        ortak = sorted(set(Y360.tolist()))
        p15 = skor.argmax(1)
        p10 = torch.tensor(ortak, device=device)[skor[:, ortak].argmax(1)]
        dogru15 = (p15 == Y360); dogru10 = (p10 == Y360)
        acc15 = dogru15.float().mean().item(); acc10 = dogru10.float().mean().item()
        d360, _ = en_yakin(dhash(X360), Htr)
        print(f"\n>>> 6c: Fruits-360 dis testi: {len(X360)} goruntu, {len(ortak)} sinif")
        print(f"    dHash: egitim setine <=5 bit benzeyen goruntu sayisi = {int((d360 <= 5).sum())}")
        sinif360, sinif360_10 = {}, {}
        for c in ortak:
            m = Y360 == c
            sinif360[classes[c]] = dogru15[m].float().mean().item()
            sinif360_10[classes[c]] = dogru10[m].float().mean().item()
            tahmin_say = torch.bincount(p15[m], minlength=15)
            en_cok = [(classes[t], int(tahmin_say[t])) for t in tahmin_say.argsort(descending=True)[:3].tolist() if tahmin_say[t] > 0]
            print(f"    {classes[c]:12s}: %{sinif360[classes[c]]*100:5.1f}  (n={int(m.sum()):4d}) | en sik tahminler: {en_cok}")
        dengeli15 = float(np.mean(list(sinif360.values()))); dengeli10 = float(np.mean(list(sinif360_10.values())))
        print(f"    Genel dogruluk (15 sinif arasindan): %{acc15*100:.2f} | sinif-dengeli: %{dengeli15*100:.2f}")
        print(f"    Sadece ortak {len(ortak)} sinif arasindan secim:  %{acc10*100:.2f} | sinif-dengeli: %{dengeli10*100:.2f}")
        klasor_acc = {}
        kl = np.array(klasor); d15 = dogru15.cpu().numpy(); p15n = p15.cpu().numpy()
        for k in sorted(set(klasor)):
            m = kl == k
            klasor_acc[k] = dict(acc=float(d15[m].mean()), n=int(m.sum()),
                                 en_sik=classes[int(np.bincount(p15n[m], minlength=15).argmax())])
        print("    Klasor bazinda (Fruits-360 klasoru: dogruluk, en sik tahmin):")
        for k, v in sorted(klasor_acc.items(), key=lambda t: -t[1]["acc"]):
            print(f"      {k:24s} %{v['acc']*100:5.1f}  n={v['n']:3d}  en sik: {v['en_sik']}")
        # Neden? Arka plan analizi: Fruits-360'in arka plani beyaz. Egitim setinde 4 kosesi beyaz olan
        # goruntuler hangi siniflarda? (koselerdeki 10x10 piksellerin ortalamasi > 220 ve std < 20)
        def beyaz_kose(X):
            X = X.float()
            k = torch.cat([X[:, :, :10, :10], X[:, :, :10, -10:], X[:, :, -10:, :10], X[:, :, -10:, -10:]], 2)
            return (k.mean((1, 2, 3)) > 220) & (k.std((1, 2, 3)) < 20)
        bk_tr = beyaz_kose(Xtr); bk_360 = beyaz_kose(X360)
        beyaz_sinif = {c: int(bk_tr[Ytr == i].sum()) for i, c in enumerate(classes)}
        print(f"    Arka plan: Fruits-360'ta kosesi beyaz goruntu %{bk_360.float().mean().item()*100:.1f} | "
              f"egitim setinde {int(bk_tr.sum())}/{len(Xtr)} (%{bk_tr.float().mean().item()*100:.1f})")
        print("    Egitimdeki beyaz arka planli goruntulerin siniflara dagilimi:",
              {c: n for c, n in sorted(beyaz_sinif.items(), key=lambda t: -t[1]) if n > 0})
        cm360 = confusion_matrix(Y360.cpu(), p15.cpu(), labels=list(range(15)))[ortak]
        SONUC["dis_test"]["fruits360"] = dict(n=len(X360), acc15=acc15, acc10=acc10, dengeli15=dengeli15,
                                              dengeli10=dengeli10, sinif_acc=sinif360, sinif_acc10=sinif360_10,
                                              klasor_acc=klasor_acc, dhash_benzer=int((d360 <= 5).sum()),
                                              cm=cm360.tolist(), beyaz_kose_360=bk_360.float().mean().item(),
                                              beyaz_kose_egitim=beyaz_sinif)
        fig, ax = plt.subplots(figsize=(11, 6.5))
        ax.imshow(cm360 / cm360.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(15)); ax.set_xticklabels(classes, rotation=90)
        ax.set_yticks(range(len(ortak))); ax.set_yticklabels([f"{classes[c]} (n={cm360[i].sum()})" for i, c in enumerate(ortak)])
        for i in range(len(ortak)):
            for j in range(15):
                if cm360[i, j]:
                    oran = cm360[i, j] / cm360[i].sum()
                    ax.text(j, i, cm360[i, j], ha="center", va="center", fontsize=7,
                            color="white" if oran > 0.5 else "black")
        ax.set_xlabel("Tahmin (modelin 15 sinifi)"); ax.set_ylabel("Gercek sinif (Fruits-360)")
        ax.set_title(f"Fruits-360 dis testi (seed 0, yeniden egitim yok) - genel %{acc15*100:.1f}, "
                     f"sinif-dengeli %{dengeli15*100:.1f}")
        plt.savefig(os.path.join(PROJE_DIR, "fruits360_karisiklik.png"), dpi=120, bbox_inches="tight"); plt.close()
        g = torch.Generator().manual_seed(0)              # her siniftan rastgele 2 ornek (sonuca bakmadan)
        ornek = [torch.nonzero(Y360 == c).flatten()[torch.randperm(int((Y360 == c).sum()), generator=g)[:2].to(device)].tolist()
                 for c in ortak]
        ornek = [i for ik in ornek for i in ik]
        fig, ax = plt.subplots(2, len(ornek) // 2, figsize=(1.9 * len(ornek) // 2, 5))
        for a, i in zip(ax.T.flat, ornek):
            a.imshow(X360[i].permute(1, 2, 0).cpu()); a.axis("off")
            a.set_title(f"{classes[Y360[i]]}\ntahmin: {classes[p15[i]]}", fontsize=8,
                        color="green" if p15[i] == Y360[i] else "red")
        plt.suptitle("Fruits-360 - her siniftan rastgele 2 goruntu ve modelin tahmini (yesil dogru, kirmizi yanlis)")
        plt.savefig(os.path.join(PROJE_DIR, "fruits360_ornekler.png"), dpi=120, bbox_inches="tight"); plt.close()
        print("Kaydedildi: fruits360_karisiklik.png, fruits360_ornekler.png")
    else:
        print("\n>>> 6c: data/fruits360 klasoru yok, Fruits-360 dis testi atlandi.")
    kaydet()
    print("Kaydedildi: kopya_kontrolu.png, bozulma_testi.png")

# =============================================================
# BOLUM 7: GERCEK DUNYAYA GENELLEME - dis veride en yuksek basari
# Bolum 6, %99.5'lik modelin farkli kamera/isik/arka planda cokuldugunu gosterdi (Fruits-360 %29.9).
# Amac: dis veride en yuksek dogruluk. YALNIZCA slayttaki yontemler kullanilir:
#   - Data augmentation (Ders 6): yatay cevirme (s.73), rastgele kirpma ve olcek (s.74),
#     renk oynatma = rastgele parlaklik ve kontrast (s.75), Cutout (s.76)
#   - Transfer learning (Ders 6 s.79-87): ImageNet'te egitilmis ResNet18, TUM katmanlar ince ayar.
#     s.86 tablosu: "quite a lot of data" + benzer veri -> "Finetune all model layers".
#     s.87: "< ~1M goruntu varsa transfer learn". Odev rehberindeki plan da ResNet18 + transfer learning.
#   - AdamW (Ders 3 s.74-78) ve cosine learning rate azaltma (Ders 3 s.83-86)
#   - Test-zamani augmentation: sabit kirpmalarin ortalamasi (Ders 6 s.74)
#   - Hiperparametre adimlari (Ders 6 s.89-95): kisa kaba LR izgarasi
# DURUSTLUK PROTOKOLU (sonuclara bakmadan yazildi):
#   - Fruits-360 bu bolumden itibaren "DIS DOGRULAMA" setidir: model secimi icin kullanilir,
#     bu yuzden secilen modelin Fruits-360 sonucu iyimserdir.
#   - Secim kurali: validation dogrulugu >= %99.0 olan adaylar arasindan Fruits-360
#     sinif-dengeli dogrulugu en yuksek olan secilir. TTA da ayni kuralla secilir.
#   - Kendi test setimiz secimde kullanilmaz; sadece secilen model icin olculur.
#   - Asil iddia, hic bakilmamis YENI bir dis test setiyle (Bolum 8) bir kez olculur.
# =============================================================
if CALISTIR["genelleme"] or CALISTIR["final_dis_test"] or CALISTIR["gelistirme2"] or CALISTIR["final_test_2"] or CALISTIR["gelistirme3"] or CALISTIR["ft3_on_kontrol"] or CALISTIR["final_test_3"]:
    from torchvision.ops import roi_align
    import torchvision.transforms.functional as TF
    from torchvision.io import encode_jpeg, decode_jpeg
    S224 = 224
    IM_ORT = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    IM_STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def klasor_oku(yol, sinif_esle=None):
        ds = datasets.ImageFolder(yol, transforms.Compose([transforms.Resize((S224, S224)), transforms.PILToTensor()]))
        X = torch.stack([x for x, _ in ds])
        Y = torch.tensor([classes.index(ds.classes[t]) if sinif_esle is None else classes.index(sinif_esle(ds.classes[t]))
                          for t in ds.targets])
        return X, Y, [os.path.basename(f) for f, _ in ds.samples]

    CACHE224 = os.path.join(PROJE_DIR, "data", "onbellek_224.pt")
    if os.path.exists(CACHE224):
        v224 = torch.load(CACHE224)
    else:
        print("224x224 goruntuler ilk kez okunuyor...")
        v224 = {ad: klasor_oku(os.path.join(DATA_DIR, ad))[:2] for ad in ["train", "validation", "test"]}
        torch.save(v224, CACHE224)
    X2tr, Y2tr = v224["train"]; X2va, Y2va = v224["validation"]; X2te, Y2te = v224["test"]
    X2tr = X2tr.pin_memory()
    F360_DIR = os.path.join(PROJE_DIR, "data", "fruits360")
    X360, Y360, d360 = klasor_oku(F360_DIR)
    ortak360 = sorted(set(Y360.tolist()))
    print(f"224 veri: train {len(X2tr)} / val {len(X2va)} / test {len(X2te)} | Fruits-360 {len(X360)}")

    # kendi normalizasyonum 224'te yeniden (sadece train'den)
    with torch.no_grad():
        t, k2 = torch.zeros(3, device=device), torch.zeros(3, device=device)
        for k in range(0, len(X2tr), 1000):
            x = X2tr[k:k+1000].to(device).float() / 255.
            t += x.mean(dim=(0, 2, 3)) * len(x); k2 += (x ** 2).mean(dim=(0, 2, 3)) * len(x)
        KENDI_ORT = (t / len(X2tr)).view(1, 3, 1, 1)
        KENDI_STD = (k2 / len(X2tr) - KENDI_ORT.view(3) ** 2).sqrt().view(1, 3, 1, 1)

    # ---------- augmentation (hepsi ekran kartinda, her goruntuye ayri rastgele deger) ----------
    def kirp_olcek(x, cikis, olcek, oran=(3 / 4, 4 / 3)):
        """Rastgele kirpma ve olcek (Ders 6 s.74): goruntunun rastgele bir bolgesini kes, cikis boyutuna getir."""
        n, _, H, W = x.shape
        alan = torch.empty(n, device=x.device).uniform_(*olcek) * H * W
        r = torch.exp(torch.empty(n, device=x.device).uniform_(math.log(oran[0]), math.log(oran[1])))
        w = torch.sqrt(alan * r).clamp(max=W); h = torch.sqrt(alan / r).clamp(max=H)
        x0 = torch.rand(n, device=x.device) * (W - w); y0 = torch.rand(n, device=x.device) * (H - h)
        kutu = torch.stack([torch.arange(n, device=x.device, dtype=x.dtype), x0, y0, x0 + w, y0 + h], 1)
        return roi_align(x, kutu, output_size=cikis, spatial_scale=1.0, sampling_ratio=2, aligned=True)

    def on_isle(xb, boyut, norm, aug=None):
        """uint8 (GPU) -> model girisi. aug: None (degerlendirme), 'temel' veya 'slayt'."""
        x = xb.float() / 255.
        n = x.size(0)
        if aug is not None:
            cevir = torch.rand(n, device=x.device) < 0.5                       # yatay cevirme (s.73)
            x = torch.where(cevir[:, None, None, None], x.flip(3), x)
        if aug == "slayt":                                                     # renk oynatma (s.75)
            b = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.6, 1.4)   # parlaklik
            c = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.6, 1.4)   # kontrast
            x = x * b
            gri = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).mean((1, 2)).view(n, 1, 1, 1)
            x = ((x - gri) * c + gri).clamp(0, 1)
        x = (x - IM_ORT) / IM_STD if norm == "imagenet" else (x - KENDI_ORT) / KENDI_STD
        if aug == "temel":                                                     # bolum 4'tekine denk: hafif kirpma
            x = kirp_olcek(x, (boyut, boyut), olcek=(0.78, 1.0), oran=(1.0, 1.0))
        elif aug == "slayt":
            x = kirp_olcek(x, (boyut, boyut), olcek=(0.25, 1.0))               # rastgele kirpma ve olcek (s.74)
            kes = torch.rand(n, device=x.device) < 0.5                         # Cutout (s.76): %50 ihtimalle
            kenar = boyut // 3
            cy = torch.randint(0, boyut, (n,), device=x.device); cx = torch.randint(0, boyut, (n,), device=x.device)
            yy = torch.arange(boyut, device=x.device).view(1, -1, 1); xx = torch.arange(boyut, device=x.device).view(1, 1, -1)
            maske = ((yy - cy.view(-1, 1, 1)).abs() <= kenar // 2) & ((xx - cx.view(-1, 1, 1)).abs() <= kenar // 2)
            x = x * (~(maske & kes.view(-1, 1, 1))).unsqueeze(1)               # 0 = veri setinin ortalamasi
        elif boyut != x.size(-1):
            x = F.interpolate(x, size=(boyut, boyut), mode="bilinear", antialias=True, align_corners=False)
        return x

    def tta_gorunumler(x, boyut):
        """Test-zamani augmentation (Ders 6 s.74): 4 kose + merkez kirpma (%87.5), her biri + ayna = 10 gorunum."""
        n, _, H, W = x.shape; s = 0.875 * H
        kutular = [(0, 0), (W - s, 0), (0, H - s), (W - s, H - s), ((W - s) / 2, (H - s) / 2)]
        out = []
        for x0, y0 in kutular:
            k = torch.tensor([[i, x0, y0, x0 + s, y0 + s] for i in range(n)], device=x.device, dtype=x.dtype)
            c = roi_align(x, k, output_size=(boyut, boyut), spatial_scale=1.0, sampling_ratio=2, aligned=True)
            out += [c, c.flip(3)]
        return out

    @torch.no_grad()
    def olasilik(model, X, boyut, norm, tta=False, bozma=None):
        """X: uint8 (CPU). Softmax olasiliklari. bozma: uint8 goruntuye uygulanan bozulma (sadece olcum)."""
        model.eval(); out = []
        parca = getattr(model, "olc_parca", 250)          # VGG16 icin daha kucuk (yalnizca bellek)
        for k in range(0, len(X), parca):
            xb = X[k:k+parca].to(device)
            if bozma is not None:
                xb = bozma(xb)
            if tta:
                x = on_isle(xb, S224, norm)
                p = torch.stack([model(v).softmax(1) for v in tta_gorunumler(x, boyut)]).mean(0)
            else:
                p = model(on_isle(xb, boyut, norm)).softmax(1)
            out.append(p)
        return torch.cat(out)

    def olc_f360(p):
        """Fruits-360: genel ve sinif-dengeli dogruluk (model 15 sinif arasindan secer)."""
        y = Y360.to(device); t = p.argmax(1)
        sinif = {classes[c]: (t[y == c] == c).float().mean().item() for c in ortak360}
        return dict(acc=(t == y).float().mean().item(), dengeli=float(np.mean(list(sinif.values()))), sinif=sinif)

    def jpeg(x, q):
        return torch.stack(decode_jpeg(encode_jpeg(list(x.cpu()), quality=q))).to(device)
    BOZULMALAR = [(f"Bulaniklik (sigma {s})", lambda x, s=s: TF.gaussian_blur(x, 4 * s + 1, s)) for s in (1, 2, 3)]
    BOZULMALAR += [(f"Gurultu (std {s})", lambda x, s=s: (x.float() + torch.randn(x.shape, device=x.device) * s * 255)
                    .clamp(0, 255).to(torch.uint8)) for s in (0.05, 0.1, 0.2)]
    BOZULMALAR += [(f"Parlaklik x{f}", lambda x, f=f: TF.adjust_brightness(x, f)) for f in (0.5, 0.7, 1.3, 1.6)]
    BOZULMALAR += [(f"JPEG kalite {q}", lambda x, q=q: jpeg(x, q)) for q in (30, 10)]
    BOZULMALAR += [(f"Donme {a} derece", lambda x, a=a: TF.rotate(x, a)) for a in (15, 30)]
    BOZULMALAR += [("Gri ton (renk yok)", lambda x: TF.rgb_to_grayscale(x, num_output_channels=3))]

    def bozulma_olc(model, X, Y, boyut, norm, tta=False):
        torch.manual_seed(0); y = Y.to(device); r = {}
        for ad, fn in BOZULMALAR:
            r[ad] = (olasilik(model, X, boyut, norm, tta, fn).argmax(1) == y).float().mean().item()
        r["ortalama"] = float(np.mean(list(r.values())))
        return r

    class ResNetInce(nn.Module):
        """ImageNet'te egitilmis ResNet (Ders 6 s.46-58). dondur=False: TUM katmanlar egitilir
        (Ders 6 s.86 'Finetune all model layers'); dondur=True: govde donuk, sadece son katman (s.85 'Linear classifier').
        bn_dondur=True: BatchNorm istatistikleri de donuk (govde egitimde de eval modunda kalir; Ders 6 s.83 'Freeze these')."""
        def __init__(self, mimari="resnet18", dondur=False, bn_dondur=False):
            super().__init__()
            self.bn_dondur = bn_dondur
            self.ag = (models.resnet50(weights=models.ResNet50_Weights.DEFAULT) if mimari == "resnet50"
                       else models.resnet18(weights=models.ResNet18_Weights.DEFAULT))
            if dondur:
                for prm in self.ag.parameters():
                    prm.requires_grad = False
            self.ag.fc = nn.Linear(self.ag.fc.in_features, 15)
        def train(self, mode=True):
            super().train(mode)
            if self.bn_dondur:
                self.ag.eval()          # son katman (Linear) eval/train modundan etkilenmez
            return self
        def forward(self, x):
            return self.ag(x)

    MODEL_FN = {"A": lambda: SebzeCNN(), "B": lambda: SebzeCNN(), "C": ResNetInce, "D": ResNetInce,
                "E": lambda: ResNetInce(dondur=True), "F": lambda: ResNetInce("resnet50"),
                "G": lambda: ResNetInce(dondur=True, bn_dondur=True),
                "H": lambda: ResNetInce("resnet50", dondur=True, bn_dondur=True),
                "I": lambda: ResNetInce("resnet50", dondur=True)}

    SWSL_URL = "https://dl.fbaipublicfiles.com/semiweaksupervision/model_files/semi_weakly_supervised_resnet50-16a12f1b.pth"
    class DonukAg(nn.Module):
        """On-egitimli ag TAM donuk (BatchNorm istatistikleri dahil, Ders 6 s.83 'Freeze these'); yalnizca son katman
        yeniden baslatilip egitilir ('Reinitialize this and train'). Bolum 11 adaylari:
          resnet101, resnet152 : torchvision ImageNet agirliklari (Ders 6 s.46-58, s.86 'Try another pretrained model')
          resnet50_swsl        : ResNet50 (mimari ayni), 940M internet goruntusuyle on-egitim + ImageNet ince ayari
                                 (Ders 6 s.81 'or internet scale data', s.87 'Model Zoo'); Facebook, CC BY-NC 4.0
          vgg16                : Ders 6 s.81-83'teki diyagramin kendisi; iki FC-4096 de donuk, son FC yeniden"""
        def __init__(self, mimari):
            super().__init__()
            if mimari == "resnet101":
                ag = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V2)
            elif mimari == "resnet152":
                ag = models.resnet152(weights=models.ResNet152_Weights.IMAGENET1K_V2)
            elif mimari == "resnet50_swsl":
                ag = models.resnet50()
                ag.load_state_dict(torch.hub.load_state_dict_from_url(SWSL_URL, progress=False, check_hash=True, weights_only=True))
            elif mimari == "vgg16":
                ag = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
                self.olc_parca = 50
            else:
                raise ValueError(mimari)
            for prm in ag.parameters():
                prm.requires_grad = False
            if mimari == "vgg16":
                ag.classifier[6] = nn.Linear(4096, 15)
            else:
                ag.fc = nn.Linear(ag.fc.in_features, 15)
            self.ag = ag
        def train(self, mode=True):
            super().train(mode)
            self.ag.eval()              # BatchNorm istatistikleri ve dropout donuk; son katman etkilenmez
            return self
        def forward(self, x):
            return self.ag(x)
    MODEL_FN.update({"J": lambda: DonukAg("resnet101"), "K": lambda: DonukAg("resnet152"),
                     "L": lambda: DonukAg("resnet50_swsl"), "M": lambda: DonukAg("vgg16")})

    def egit2(ad, model_fn, boyut, norm, aug, epochs, lr, opt="adamw", wd=0.01, cosine=True, seed=0):
        torch.manual_seed(seed)
        model = model_fn().to(device)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = (torch.optim.AdamW(params, lr=lr, weight_decay=wd) if opt == "adamw"
                     else torch.optim.Adam(params, lr=lr, weight_decay=wd))
        n = len(X2tr); adim = epochs * math.ceil(n / BATCH)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, adim) if cosine else None
        hist = {k: [] for k in ["train_loss", "val_acc", "val_loss"]}
        en_iyi, best_state, best_epoch = (-1, 0), None, 0
        print(f">>> {ad} | parametre: {parametre_sayisi(model):,} | giris {boyut} | aug={aug} | lr={lr} | {epochs} epoch")
        t0 = time.time(); y_va = Y2va.to(device)
        for ep in range(epochs):
            model.train(); running = 0.0; perm = torch.randperm(n)
            for k in range(0, n, BATCH):
                idx = perm[k:k + BATCH]
                xb = X2tr[idx].to(device, non_blocking=True); yb = Y2tr[idx].to(device)
                loss = F.cross_entropy(model(on_isle(xb, boyut, norm, aug)), yb)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                if sched: sched.step()
                running += loss.item() * len(idx)
            p = olasilik(model, X2va, boyut, norm)
            va_acc = (p.argmax(1) == y_va).float().mean().item()
            va_loss = F.nll_loss(p.clamp_min(1e-12).log(), y_va).item()
            hist["train_loss"].append(running / n); hist["val_acc"].append(va_acc); hist["val_loss"].append(va_loss)
            print(f"    epoch {ep+1:2d}/{epochs} | train_loss={running/n:.4f} | val_acc={va_acc:.4f} | val_loss={va_loss:.4f}")
            if (va_acc, -va_loss) > en_iyi:            # en yuksek val dogrulugu; esitlikte dusuk val kaybi
                en_iyi, best_epoch = (va_acc, -va_loss), ep + 1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        sure = time.time() - t0
        print(f"    En iyi val_acc={en_iyi[0]:.4f} (epoch {best_epoch}) | sure {sure:.0f} sn")
        return model, dict(hist=hist, best_val=en_iyi[0], best_epoch=best_epoch, sure=sure, params=parametre_sayisi(model))

    def aday_olc(model, boyut, norm, tta=False):
        p_va = olasilik(model, X2va, boyut, norm, tta)
        r = dict(val=(p_va.argmax(1) == Y2va.to(device)).float().mean().item())
        r["f360"] = olc_f360(olasilik(model, X360, boyut, norm, tta))
        return r

if CALISTIR["genelleme"]:
    print("#" * 70); print("# BOLUM 7: GERCEK DUNYAYA GENELLEME"); print("#" * 70)
    Xtr, Xva, Xte = Xtr.cpu(), Xva.cpu(), Xte.cpu(); torch.cuda.empty_cache()   # 128'lik veri burada gerekmiyor
    G = SONUC.setdefault("genelleme", {})
    G["protokol"] = ("Fruits-360 = dis dogrulama (secim icin). Kural: val >= %99.0 olanlar arasinda Fruits-360 "
                     "sinif-dengeli dogrulugu en yuksek aday; TTA ayni kuralla. Test seti secimde kullanilmadi. "
                     "Final iddia: hic bakilmamis yeni dis test seti (Bolum 8). "
                     "2. tur (1. turun sonucundan sonra, yine final testten once eklendi): E = govdesi donuk ResNet18 "
                     "(Ders 6 s.85), F = ResNet50 tum katmanlar ince ayar (Ders 6 s.46-58, s.86); ayni secim kurali.")
    G.setdefault("adaylar", {})
    durumlar = {}

    # A: mevcut model (Bolum 4, seed 0) ayni hatla olculur
    if "A" not in G["adaylar"]:
        mA = SebzeCNN().to(device); mA.load_state_dict(torch.load(os.path.join(PROJE_DIR, "sebze_model.pth"), map_location=device))
        G["adaylar"]["A"] = dict(ad="A - Mevcut SebzeCNN (sifirdan, temel aug)", boyut=IMG, norm="kendi", **aday_olc(mA, IMG, "kendi"))
        kaydet()

    # 7a: ResNet ince ayar icin kisa kaba LR izgarasi (Ders 6 s.89-90, adim 3-4): 2 epoch, val kaybina gore
    if "lr" not in G:
        G["lr"] = {}
        for lr in [1e-3, 3e-4, 1e-4, 3e-5]:
            _, r = egit2(f"LR araması {lr}", ResNetInce, S224, "imagenet", "slayt", epochs=2, lr=lr, cosine=False)
            G["lr"][str(lr)] = dict(val_acc=r["hist"]["val_acc"][-1], val_loss=r["hist"]["val_loss"][-1])
            kaydet()
    LR_FT = float(min(G["lr"], key=lambda k: G["lr"][k]["val_loss"]))
    print(f">>> Secilen ince ayar LR: {LR_FT} (en dusuk val kaybi)")

    adaylar = [
        ("B", "B - SebzeCNN (sifirdan) + slayt augmentation", lambda: SebzeCNN(), IMG, "kendi", "slayt",
         dict(epochs=EPOCHS, lr=LR, opt="adam", wd=0.0, cosine=False)),
        ("C", "C - ResNet18 tum katmanlar ince ayar + temel aug", ResNetInce, S224, "imagenet", "temel",
         dict(epochs=10, lr=LR_FT)),
        ("D", "D - ResNet18 tum katmanlar ince ayar + slayt augmentation", ResNetInce, S224, "imagenet", "slayt",
         dict(epochs=10, lr=LR_FT)),
        # 2. tur: temel aug (1. turda temel aug, slayt aug'dan iyi cikti)
        ("E", "E - ResNet18 govde donuk, sadece son katman + temel aug", MODEL_FN["E"], S224, "imagenet", "temel",
         dict(epochs=10, lr=1e-3)),
        ("F", "F - ResNet50 tum katmanlar ince ayar + temel aug", MODEL_FN["F"], S224, "imagenet", "temel",
         dict(epochs=10, lr=LR_FT)),
    ]
    for kod, ad, fn, boyut, norm, aug, cfg in adaylar:
        if kod in G["adaylar"]:
            print("atlandi (zaten var):", ad); continue
        model, r = egit2(ad, fn, boyut, norm, aug, **cfg)
        G["adaylar"][kod] = dict(ad=ad, boyut=boyut, norm=norm, aug=aug, cfg={k: v for k, v in cfg.items()},
                                 hist=r["hist"], best_epoch=r["best_epoch"], sure=r["sure"], params=r["params"],
                                 **aday_olc(model, boyut, norm))
        torch.save(model.state_dict(), os.path.join(PROJE_DIR, "data", f"aday_{kod}_seed0.pth"))
        print(f"    {kod}: val %{G['adaylar'][kod]['val']*100:.2f} | Fruits-360 genel %{G['adaylar'][kod]['f360']['acc']*100:.1f}"
              f" sinif-dengeli %{G['adaylar'][kod]['f360']['dengeli']*100:.1f}\n")
        kaydet()

    # 7b: secim (kural yukarida, sonuclardan once yazildi)
    uygun = {k: v for k, v in G["adaylar"].items() if v["val"] >= 0.99}
    secilen = max(uygun, key=lambda k: uygun[k]["f360"]["dengeli"])
    print("\n>>> ADAYLAR (val | Fruits-360 genel | sinif-dengeli):")
    for k, v in G["adaylar"].items():
        print(f"    {v['ad']:58s} %{v['val']*100:6.2f} | %{v['f360']['acc']*100:5.1f} | %{v['f360']['dengeli']*100:5.1f}")
    print(f">>> SECILEN: {G['adaylar'][secilen]['ad']}")
    A = G["adaylar"][secilen]
    sec_fn = MODEL_FN[secilen]
    def yukle(yol):
        m = sec_fn().to(device); m.load_state_dict(torch.load(yol, map_location=device)); return m
    yol0 = os.path.join(PROJE_DIR, "sebze_model.pth") if secilen == "A" else os.path.join(PROJE_DIR, "data", f"aday_{secilen}_seed0.pth")
    m0 = yukle(yol0)
    tta_r = aday_olc(m0, A["boyut"], A["norm"], tta=True)
    tta = tta_r["val"] >= 0.99 and tta_r["f360"]["dengeli"] > A["f360"]["dengeli"]
    G["tta"] = dict(secilen=secilen, val=tta_r["val"], f360=tta_r["f360"], kullan=tta)
    print(f">>> TTA: val %{tta_r['val']*100:.2f} | Fruits-360 sinif-dengeli %{tta_r['f360']['dengeli']*100:.1f} -> "
          f"{'KULLANILACAK' if tta else 'kullanilmayacak'}")
    kaydet()

    # 7c: secilen ayar 3 seed; test seti burada, secim bittikten sonra olculur
    FN = G.setdefault("final", {"secilen": secilen, "tta": tta, "seeds": {}})
    if FN.get("secilen") != secilen or FN.get("tta") != tta:     # secim degistiyse final bastan
        print(f">>> Secim degisti ({FN.get('secilen')} -> {secilen}); final 3 seed bastan.")
        G["onceki_final"] = FN; FN = G["final"] = {"secilen": secilen, "tta": tta, "seeds": {}}
    for s in SEEDS:
        yol = os.path.join(PROJE_DIR, "data", f"final_{secilen}_seed{s}.pth")
        if str(s) in FN["seeds"] and os.path.exists(yol):
            continue
        if s == 0:
            m = m0
        else:
            ayarlar = {a[0]: a for a in adaylar}
            ayarlar["A"] = ("A", "A - SebzeCNN (sifirdan, temel aug)", lambda: SebzeCNN(), IMG, "kendi", "temel",
                            dict(epochs=EPOCHS, lr=LR, opt="adam", wd=0.0, cosine=False))
            kod, ad, fn, boyut, norm, aug, cfg = ayarlar[secilen]
            m, _ = egit2(f"FINAL {ad} - seed {s}", fn, boyut, norm, aug, seed=s, **cfg)
        torch.save(m.state_dict(), yol)
        p_te = olasilik(m, X2te, A["boyut"], A["norm"], tta)
        FN["seeds"][str(s)] = dict(test=(p_te.argmax(1) == Y2te.to(device)).float().mean().item(),
                                   **aday_olc(m, A["boyut"], A["norm"], tta))
        print(f"    seed {s}: test %{FN['seeds'][str(s)]['test']*100:.2f} | val %{FN['seeds'][str(s)]['val']*100:.2f}"
              f" | Fruits-360 sinif-dengeli %{FN['seeds'][str(s)]['f360']['dengeli']*100:.1f}")
        kaydet()
    for k in ["test", "val"]:
        v = [FN["seeds"][s][k] for s in FN["seeds"]]; FN[k + "_ort"], FN[k + "_std"] = float(np.mean(v)), float(np.std(v))
    v = [FN["seeds"][s]["f360"]["dengeli"] for s in FN["seeds"]]; FN["f360_dengeli_ort"], FN["f360_dengeli_std"] = float(np.mean(v)), float(np.std(v))
    v = [FN["seeds"][s]["f360"]["acc"] for s in FN["seeds"]]; FN["f360_acc_ort"], FN["f360_acc_std"] = float(np.mean(v)), float(np.std(v))
    print(f">>> FINAL (3 seed): test %{FN['test_ort']*100:.2f} +- %{FN['test_std']*100:.2f} | Fruits-360 sinif-dengeli "
          f"%{FN['f360_dengeli_ort']*100:.1f} +- %{FN['f360_dengeli_std']*100:.1f}")
    # bozulma testi (test seti): eski model ile yeni model ayni hatla
    if "bozulma" not in FN:
        mA = SebzeCNN().to(device); mA.load_state_dict(torch.load(os.path.join(PROJE_DIR, "sebze_model.pth"), map_location=device))
        FN["bozulma"] = dict(eski=bozulma_olc(mA, X2te, Y2te, IMG, "kendi"),
                            yeni=bozulma_olc(yukle(os.path.join(PROJE_DIR, "data", f"final_{secilen}_seed0.pth")), X2te, Y2te, A["boyut"], A["norm"], tta))
        kaydet()
    import shutil
    shutil.copy(os.path.join(PROJE_DIR, "data", f"final_{secilen}_seed0.pth"), os.path.join(PROJE_DIR, "sebze_model_final.pth"))
    print("Kaydedildi: sebze_model_final.pth (secilen modelin seed 0 agirliklari)")


# =============================================================
# BOLUM 8: FINAL DIS TEST - hic bakilmamis yeni veri seti, BIR KEZ
# data/final_dis_test/<bizim sinif adi>/... ; esleme kurali data/final_dis_test_esleme.json'da,
# model calistirilmadan once yazildi. Hicbir karar bu sonuca gore verilmez.
# =============================================================
if CALISTIR["final_dis_test"]:
    FD = os.path.join(PROJE_DIR, "data", "final_dis_test")
    if not os.path.isdir(FD):
        print("\n>>> BOLUM 8: data/final_dis_test yok, final dis test atlandi.")
    else:
        print("#" * 70); print("# BOLUM 8: FINAL DIS TEST (bir kez)"); print("#" * 70)
        Xf, Yf, df = klasor_oku(FD)
        ortakf = sorted(set(Yf.tolist()))
        def dh(X):
            g = F.interpolate(X.float().mean(1, keepdim=True), size=(8, 9), mode="area")
            return (g[..., 1:] > g[..., :-1]).flatten(1).float()
        def kucuk(X):
            return F.interpolate(X.float(), size=32, mode="area").flatten(1)
        k_tr = torch.cat([kucuk(X2tr[k:k+2000].to(device)) for k in range(0, len(X2tr), 2000)])
        k_f = kucuk(Xf.to(device))
        rms = torch.cat([torch.cdist(k_f[k:k+500], k_tr).min(1).values for k in range(0, len(k_f), 500)]) / math.sqrt(32 * 32 * 3)
        # --- kopya kontrolu: egitim setine en yakin goruntu (piksel RMS ve dHash) ---
        h_tr = torch.cat([dh(X2tr[k:k+2000].to(device)) for k in range(0, len(X2tr), 2000)])
        h_f = dh(Xf.to(device))
        dham = (h_f @ (1 - h_tr).T + (1 - h_f) @ h_tr.T).min(1).values
        kopya = ((rms <= 5) | (dham <= 5)).cpu()
        # --- on kayitli goruntu duzeyi ayrim: mor patlican (egitim setinde 0/1000) ---
        from PIL import Image
        def mor_oran(yol):
            im = Image.open(yol).convert("RGB"); im.thumbnail((96, 96))
            h, s_, v = [np.asarray(c, dtype=np.float32) / 255 for c in im.convert("HSV").split()]
            h = h * 360
            return float(((h >= 250) & (h <= 330) & (s_ > .25) & (v > .12)).mean())
        B = classes.index("Brinjal")
        mor = torch.tensor([Yf[i].item() == B and mor_oran(os.path.join(FD, classes[Yf[i]], df[i])) > 0.10
                            for i in range(len(Yf))])
        bri = (Yf == B)
        def olc(p):
            y = Yf.to(device); t = p.argmax(1)
            sinif = {classes[c]: (t[y == c] == c).float().mean().item() for c in ortakf}
            dogru = (t == y).cpu()
            return dict(acc=dogru.float().mean().item(), dengeli=float(np.mean(list(sinif.values()))), sinif=sinif,
                        dengeli_brinjal_haric=float(np.mean([v for k, v in sinif.items() if k != "Brinjal"])),
                        brinjal_mor=dogru[mor].float().mean().item(), brinjal_diger=dogru[bri & ~mor].float().mean().item(),
                        acc_kopyasiz=dogru[~kopya].float().mean().item(),
                        sinif_kopyasiz={classes[c]: dogru[(Yf == c) & ~kopya].float().mean().item() for c in ortakf},
                        cm=confusion_matrix(y.cpu(), t.cpu(), labels=list(range(15)))[ortakf].tolist(),
                        tahmin=t.cpu().tolist())
        R = dict(n=len(Xf), siniflar=[classes[c] for c in ortakf], sinif_n={classes[c]: int((Yf == c).sum()) for c in ortakf},
                 kopya_rms5=int((rms <= 5).sum()), kopya_dhash5=int((dham <= 5).sum()), kopya=int(kopya.sum()),
                 brinjal_mor_n=int(mor.sum()), brinjal_diger_n=int((bri & ~mor).sum()))
        mA = SebzeCNN().to(device); mA.load_state_dict(torch.load(os.path.join(PROJE_DIR, "sebze_model.pth"), map_location=device))
        R["eski_model"] = olc(olasilik(mA, Xf, IMG, "kendi"))
        Fn = SONUC["genelleme"]["final"]; sec = Fn["secilen"]; Ad = SONUC["genelleme"]["adaylar"][sec]
        sec_fn = MODEL_FN[sec]; R["secilen"] = sec; R["tta"] = Fn["tta"]
        R["yeni_model"] = {}
        for s in SEEDS:
            m = sec_fn().to(device); m.load_state_dict(torch.load(os.path.join(PROJE_DIR, "data", f"final_{sec}_seed{s}.pth"), map_location=device))
            R["yeni_model"][str(s)] = olc(olasilik(m, Xf, Ad["boyut"], Ad["norm"], Fn["tta"]))
        for mdl in [R["eski_model"]] + list(R["yeni_model"].values()):
            mdl["dengeli_kopyasiz"] = float(np.mean(list(mdl["sinif_kopyasiz"].values())))
        R["kopya_sinif"] = {classes[c]: int(((Yf == c) & kopya).sum()) for c in ortakf}
        for k in ["acc", "dengeli", "dengeli_brinjal_haric", "brinjal_mor", "brinjal_diger", "acc_kopyasiz", "dengeli_kopyasiz"]:
            v = [R["yeni_model"][s][k] for s in R["yeni_model"]]
            R[f"yeni_{k}_ort"], R[f"yeni_{k}_std"] = float(np.mean(v)), float(np.std(v))
        R["yeni_sinif_ort"] = {c: float(np.mean([R["yeni_model"][s]["sinif"][c] for s in R["yeni_model"]])) for c in R["siniflar"]}
        R["yeni_sinif_kopyasiz_ort"] = {c: float(np.mean([R["yeni_model"][s]["sinif_kopyasiz"][c] for s in R["yeni_model"]])) for c in R["siniflar"]}
        SONUC["final_dis_test"] = R; kaydet()

        # --- sekiller (yalnizca aciklama icin; hicbir karar bunlara gore verilmez) ---
        fig, axs = plt.subplots(2, 1, figsize=(9.5, 11.5))
        for ax, (bas, cm) in zip(axs, [("Eski model (sifirdan CNN)", R["eski_model"]["cm"]),
                                       (f"Yeni model ({sec}, seed 0)", R["yeni_model"]["0"]["cm"])]):
            cm = np.array(cm)
            ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(15)); ax.set_xticklabels(classes, rotation=90)
            ax.set_yticks(range(len(ortakf))); ax.set_yticklabels([f"{classes[c]} (n={cm[i].sum()})" for i, c in enumerate(ortakf)])
            for i in range(len(ortakf)):
                for j in range(15):
                    if cm[i, j]:
                        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                                color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black")
            ax.set_xlabel("Tahmin (modelin 15 sinifi)"); ax.set_title(bas)
        for ax in axs: ax.set_ylabel("Gercek sinif (final dis test)")
        plt.subplots_adjust(hspace=0.55, top=0.93)
        plt.suptitle("Final dis test karisiklik matrisleri (satir = gercek sinif, renk = satir icindeki oran)")
        plt.savefig(os.path.join(PROJE_DIR, "final_karisiklik.png"), dpi=120, bbox_inches="tight"); plt.close()

        g = torch.Generator().manual_seed(0); t0 = torch.tensor(R["yeni_model"]["0"]["tahmin"])
        hatali = [c for c in ortakf if ((Yf == c) & (t0 != c)).any()]       # hatasi olmayan sinif yer almaz
        satir = math.ceil(len(hatali) / 3)                                   # her satirda 3 sinif x 3 ornek
        fig, ax = plt.subplots(satir, 9, figsize=(15, 2.05 * satir), squeeze=False)
        for a in ax.flat: a.axis("off")
        for q, c in enumerate(hatali):
            yanlis = torch.nonzero((Yf == c) & (t0 != c)).flatten()
            yanlis = yanlis[torch.randperm(len(yanlis), generator=g)[:3]]
            for k, i in enumerate(yanlis):
                a = ax[q // 3, (q % 3) * 3 + k]; a.imshow(Xf[i].permute(1, 2, 0))
                a.set_title(f"{classes[c]} -> {classes[t0[i]]}", fontsize=8, color="red")
        plt.subplots_adjust(top=0.9, wspace=0.08, hspace=0.3)
        plt.suptitle(f"Yeni modelin ({sec}, seed 0) yanlis bildigi rastgele ornekler (gercek -> tahmin)", y=0.98)
        plt.savefig(os.path.join(PROJE_DIR, "final_hatalar.png"), dpi=110, bbox_inches="tight"); plt.close()

        g = torch.Generator().manual_seed(0)
        fig, ax = plt.subplots(len(ortakf), 10, figsize=(14, 1.5 * len(ortakf)))
        for r, c in enumerate(ortakf):
            it = torch.nonzero(Y2tr == c).flatten(); it = it[torch.randperm(len(it), generator=g)[:5]]
            ik = torch.nonzero(Yf == c).flatten(); ik = ik[torch.randperm(len(ik), generator=g)[:5]]
            for k, (X_, i) in enumerate([(X2tr, i) for i in it] + [(Xf, i) for i in ik]):
                a = ax[r, k]; a.imshow(X_[i].permute(1, 2, 0)); a.set_xticks([]); a.set_yticks([])
                if k == 0: a.set_ylabel(classes[c], fontsize=9)
                if r == 0: a.set_title("egitim seti" if k < 5 else "final dis test", fontsize=9)
        plt.subplots_adjust(top=0.94); plt.suptitle("Ayni sinif adi, farkli gorunum: her siniftan rastgele 5 egitim ve 5 final dis test goruntusu", y=0.99)
        plt.savefig(os.path.join(PROJE_DIR, "kapsam_karsilastirma.png"), dpi=100, bbox_inches="tight"); plt.close()
        print("Kaydedildi: final_karisiklik.png, final_hatalar.png, kapsam_karsilastirma.png")

        E_, Y_ = R["eski_model"], R
        print(f">>> {len(Xf)} goruntu, {len(ortakf)} sinif | egitime cok benzeyen (RMS<=5 veya dHash<=5): {R['kopya']}")
        print(f"    {'':28s} {'genel':>8s} {'dengeli':>8s} {'Brinjal haric':>14s} {'mor patl.':>10s} {'diger patl.':>12s}")
        print(f"    {'Eski model (sifirdan CNN)':28s} %{E_['acc']*100:6.1f} %{E_['dengeli']*100:6.1f} %{E_['dengeli_brinjal_haric']*100:12.1f}"
              f" %{E_['brinjal_mor']*100:8.1f} %{E_['brinjal_diger']*100:10.1f}")
        print(f"    {'Yeni model (3 seed ort.)':28s} %{Y_['yeni_acc_ort']*100:6.1f} %{Y_['yeni_dengeli_ort']*100:6.1f} "
              f"%{Y_['yeni_dengeli_brinjal_haric_ort']*100:12.1f} %{Y_['yeni_brinjal_mor_ort']*100:8.1f} %{Y_['yeni_brinjal_diger_ort']*100:10.1f}")
        print(f"    (yeni model std: genel %{Y_['yeni_acc_std']*100:.1f}, dengeli %{Y_['yeni_dengeli_std']*100:.1f}; "
              f"mor patlican n={R['brinjal_mor_n']}, diger n={R['brinjal_diger_n']})")
        print(f"    Kopyalar cikarilinca (n={R['n'] - R['kopya']}): eski genel %{E_['acc_kopyasiz']*100:.1f} dengeli %{E_['dengeli_kopyasiz']*100:.1f} | "
              f"yeni genel %{Y_['yeni_acc_kopyasiz_ort']*100:.1f} +- %{Y_['yeni_acc_kopyasiz_std']*100:.1f} "
              f"dengeli %{Y_['yeni_dengeli_kopyasiz_ort']*100:.1f} +- %{Y_['yeni_dengeli_kopyasiz_std']*100:.1f}")
        for c in R["siniflar"]:
            print(f"      {c:12s} n={R['sinif_n'][c]:4d} (kopya {R['kopya_sinif'][c]:2d}) | eski %{E_['sinif'][c]*100:5.1f} -> kopyasiz %{E_['sinif_kopyasiz'][c]*100:5.1f}"
                  f" | yeni %{R['yeni_sinif_ort'][c]*100:5.1f} -> kopyasiz %{R['yeni_sinif_kopyasiz_ort'][c]*100:5.1f}")

# =============================================================
# BOLUM 9: GELISTIRME TURU (final test 2'den once)
# Bolum 8'deki Kaggle seti olculdu ve raporlandi; bundan sonra GELISTIRME setidir (Fruits-360 gibi).
# Kural ve adaylar data/final_test_2_esleme.json'a egitimden once yazildi:
#   puan = (Fruits-360 sinif-dengeli + Kaggle kopyasiz sinif-dengeli) / 2, val >= %99.0 sart.
#   En iyi aday E'yi seed 0'da gecerse 3 seed; 3 seed ortalamasi E'yi gecerse yeni model olur.
# Adaylar (E ile 2x2 duzen): G = ResNet18 tam donuk (BatchNorm istatistikleri dahil, Ders 6 s.83),
#   H = ResNet50 tam donuk (s.86 'Try another pretrained model'), I = ResNet50 govde donuk (E'nin ResNet50 hali).
# =============================================================
if CALISTIR["gelistirme2"] or CALISTIR["final_test_2"] or CALISTIR["gelistirme3"] or CALISTIR["ft3_on_kontrol"] or CALISTIR["final_test_3"]:
    def egitime_kopya(X):
        """Bolum 8 ile ayni kural: egitim setine en yakin goruntu 32x32 piksel RMS<=5 veya dHash<=5 bit."""
        def dh(X):
            g = F.interpolate(X.float().mean(1, keepdim=True), size=(8, 9), mode="area")
            return (g[..., 1:] > g[..., :-1]).flatten(1).float()
        def kucuk(X):
            return F.interpolate(X.float(), size=32, mode="area").flatten(1)
        k_tr = torch.cat([kucuk(X2tr[k:k+2000].to(device)) for k in range(0, len(X2tr), 2000)])
        h_tr = torch.cat([dh(X2tr[k:k+2000].to(device)) for k in range(0, len(X2tr), 2000)])
        rms, dham = [], []
        for k in range(0, len(X), 500):
            xb = X[k:k+500].to(device)
            rms.append(torch.cdist(kucuk(xb), k_tr).min(1).values / math.sqrt(32 * 32 * 3))
            h = dh(xb); dham.append((h @ (1 - h_tr).T + (1 - h) @ h_tr.T).min(1).values)
        rms, dham = torch.cat(rms).cpu(), torch.cat(dham).cpu()
        return (rms <= 5) | (dham <= 5), rms, dham

if CALISTIR["gelistirme2"]:
    print("#" * 70); print("# BOLUM 9: GELISTIRME TURU (Fruits-360 + Kaggle = gelistirme seti)"); print("#" * 70)
    Xtr, Xva, Xte = Xtr.cpu(), Xva.cpu(), Xte.cpu(); torch.cuda.empty_cache()
    GL = SONUC.setdefault("gelistirme2", {})
    GL["protokol"] = ("Kaggle (Bolum 8) olculup raporlandiktan sonra gelistirme setine donustu. Puan = (Fruits-360 sinif-dengeli + "
                      "Kaggle kopyasiz sinif-dengeli)/2, val >= %99.0. Kural ve adaylar egitimden once data/final_test_2_esleme.json'a yazildi.")
    Xk, Yk, _ = klasor_oku(os.path.join(PROJE_DIR, "data", "final_dis_test"))
    kopya_k = egitime_kopya(Xk)[0]
    ortakk = sorted(set(Yk.tolist()))
    print(f"Gelistirme: Fruits-360 {len(X360)} | Kaggle {len(Xk)} (kopyasiz {int((~kopya_k).sum())})")

    def gelistirme_olc(model, boyut, norm):
        r = aday_olc(model, boyut, norm)
        t = olasilik(model, Xk, boyut, norm).argmax(1).cpu(); dogru = (t == Yk)
        sinif = {classes[c]: dogru[(Yk == c) & ~kopya_k].float().mean().item() for c in ortakk}
        r["kaggle"] = dict(acc_kopyasiz=dogru[~kopya_k].float().mean().item(), dengeli_kopyasiz=float(np.mean(list(sinif.values()))),
                           sinif_kopyasiz=sinif)
        r["puan"] = (r["f360"]["dengeli"] + r["kaggle"]["dengeli_kopyasiz"]) / 2
        return r
    def yaz(kod, r):
        print(f"    {kod}: val %{r['val']*100:.2f} | Fruits-360 dengeli %{r['f360']['dengeli']*100:.1f} | "
              f"Kaggle kopyasiz dengeli %{r['kaggle']['dengeli_kopyasiz']*100:.1f} | PUAN {r['puan']*100:.2f}")
    def yukle_kod(kod, yol):
        m = MODEL_FN[kod]().to(device); m.load_state_dict(torch.load(yol, map_location=device)); return m

    # taban: E (Bolum 7'nin final modeli), 3 seed ayni hatla yeniden olculur
    GL.setdefault("E", {})
    for s in SEEDS:
        if str(s) not in GL["E"]:
            GL["E"][str(s)] = gelistirme_olc(yukle_kod("E", os.path.join(PROJE_DIR, "data", f"final_E_seed{s}.pth")), S224, "imagenet")
            kaydet()
        yaz(f"E seed {s}", GL["E"][str(s)])
    GL["E_puan_ort"] = float(np.mean([GL["E"][s]["puan"] for s in GL["E"]]))

    adaylar2 = [("G", "G - ResNet18 tam donuk (BatchNorm istatistikleri dahil) + son katman"),
                ("H", "H - ResNet50 tam donuk (BatchNorm istatistikleri dahil) + son katman"),
                ("I", "I - ResNet50 govde donuk (BatchNorm istatistikleri guncellenir) + son katman")]
    cfg2 = dict(epochs=10, lr=1e-3)                       # E ile ayni ayar; gelistirme setine gore ayarlanmadi
    GL.setdefault("adaylar", {})
    for kod, ad in adaylar2:
        if kod not in GL["adaylar"]:
            model, r = egit2(ad, MODEL_FN[kod], S224, "imagenet", "temel", **cfg2)
            GL["adaylar"][kod] = dict(ad=ad, hist=r["hist"], best_epoch=r["best_epoch"], sure=r["sure"], params=r["params"],
                                      **gelistirme_olc(model, S224, "imagenet"))
            torch.save(model.state_dict(), os.path.join(PROJE_DIR, "data", f"aday_{kod}_seed0.pth"))
            kaydet()
        yaz(kod, GL["adaylar"][kod])

    uygun = {k: v for k, v in GL["adaylar"].items() if v["val"] >= 0.99}
    en_iyi = max(uygun, key=lambda k: uygun[k]["puan"]) if uygun else None
    GL["seed0_en_iyi"] = en_iyi
    yeni = "E"
    if en_iyi and uygun[en_iyi]["puan"] > GL["E"]["0"]["puan"]:
        print(f">>> {en_iyi} seed 0'da E'yi gecti ({uygun[en_iyi]['puan']*100:.2f} > {GL['E']['0']['puan']*100:.2f}); 3 seed ile dogrulaniyor.")
        S3 = GL.setdefault("seeds", {}).setdefault(en_iyi, {})
        for s in SEEDS:
            yol = os.path.join(PROJE_DIR, "data", f"final2_{en_iyi}_seed{s}.pth")
            if str(s) in S3 and os.path.exists(yol):
                yaz(f"{en_iyi} seed {s}", S3[str(s)]); continue
            if s == 0:
                m = yukle_kod(en_iyi, os.path.join(PROJE_DIR, "data", f"aday_{en_iyi}_seed0.pth"))
            else:
                m, _ = egit2(f"{en_iyi} - seed {s}", MODEL_FN[en_iyi], S224, "imagenet", "temel", seed=s, **cfg2)
            torch.save(m.state_dict(), yol)
            r = gelistirme_olc(m, S224, "imagenet")
            r["test"] = (olasilik(m, X2te, S224, "imagenet").argmax(1) == Y2te.to(device)).float().mean().item()
            S3[str(s)] = r; kaydet(); yaz(f"{en_iyi} seed {s}", r)
        ort = float(np.mean([S3[s]["puan"] for s in S3]))
        GL[f"{en_iyi}_puan_ort"] = ort
        print(f">>> 3 seed ortalama puan: {en_iyi} {ort*100:.2f} | E {GL['E_puan_ort']*100:.2f}")
        if ort > GL["E_puan_ort"]:
            yeni = en_iyi
    else:
        print(">>> Hicbir aday seed 0'da E'yi gecemedi.")
    GL["yeni_secilen"] = yeni
    print(f">>> GELISTIRME SONUCU: final test 2'de olculecek model = {yeni}" + ("" if yeni == "E" else " (ve karsilastirma icin E)"))
    if yeni != "E":
        import shutil
        shutil.copy(os.path.join(PROJE_DIR, "data", f"final2_{yeni}_seed0.pth"), os.path.join(PROJE_DIR, "sebze_model_final2.pth"))
        print("Kaydedildi: sebze_model_final2.pth")
    kaydet()


# =============================================================
# BOLUM 10: FINAL TEST 2 - Banglades pazar fotograflari, 15 sinifin hepsi, BIR KEZ
# data/final_test_2/<bizim sinif adi>/<kaynak sinif>__<dosya> ; esleme, olcumler ve modeller
# data/final_test_2_esleme.json'a veri indirilmeden once yazildi. Hicbir karar bu sonuca gore verilmez.
# =============================================================
if CALISTIR["final_test_2"]:
    FT2 = os.path.join(PROJE_DIR, "data", "final_test_2")
    if not os.path.isdir(FT2) or "yeni_secilen" not in SONUC.get("gelistirme2", {}):
        print("\n>>> BOLUM 10: final_test_2 yok ya da Bolum 9 tamamlanmadi; atlandi.")
    else:
        print("#" * 70); print("# BOLUM 10: FINAL TEST 2 (bir kez)"); print("#" * 70)
        from PIL import Image, ImageOps
        def exif_yukle(yol):            # telefon fotografi: EXIF yon etiketi uygulanir (on kayitta yazildi)
            with open(yol, "rb") as f:
                return ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        ds = datasets.ImageFolder(FT2, transforms.Compose([transforms.Resize((S224, S224)), transforms.PILToTensor()]), loader=exif_yukle)
        X3 = torch.stack([x for x, _ in ds]); Y3 = torch.tensor([classes.index(ds.classes[t]) for t in ds.targets])
        d3 = [os.path.basename(f) for f, _ in ds.samples]
        kaynak3 = [b.split("__")[0] for b in d3]
        kopya3, rms3, dham3 = egitime_kopya(X3)
        def mor_oran(yol):              # Bolum 8 ile ayni HSV kurali
            im = Image.open(yol).convert("RGB"); im.thumbnail((96, 96))
            h, s_, v = [np.asarray(c, dtype=np.float32) / 255 for c in im.convert("HSV").split()]
            h = h * 360
            return float(((h >= 250) & (h <= 330) & (s_ > .25) & (v > .12)).mean())
        B = classes.index("Brinjal")
        mor3 = torch.tensor([Y3[i].item() == B and mor_oran(ds.samples[i][0]) > 0.10 for i in range(len(Y3))])
        bri3 = (Y3 == B)
        az = [c for c in range(15) if (Y3 == c).sum() < 10]
        def olc3(p):
            t = p.argmax(1).cpu(); dogru = (t == Y3)
            sinif = {classes[c]: dogru[Y3 == c].float().mean().item() for c in range(15)}
            sk = {classes[c]: dogru[(Y3 == c) & ~kopya3].float().mean().item() for c in range(15) if ((Y3 == c) & ~kopya3).any()}
            r = dict(acc=dogru.float().mean().item(), dengeli=float(np.mean(list(sinif.values()))), sinif=sinif,
                     dengeli_az_haric=float(np.mean([v for k, v in sinif.items() if classes.index(k) not in az])),
                     acc_kopyasiz=dogru[~kopya3].float().mean().item(), dengeli_kopyasiz=float(np.mean(list(sk.values()))), sinif_kopyasiz=sk,
                     brinjal_mor=dogru[mor3].float().mean().item() if mor3.any() else None,
                     brinjal_diger=dogru[bri3 & ~mor3].float().mean().item() if (bri3 & ~mor3).any() else None,
                     kaynak={k: dogru[torch.tensor([x == k for x in kaynak3])].float().mean().item() for k in ["Flat_Bean", "Yardlong_bean"]},
                     cm=confusion_matrix(Y3, t, labels=list(range(15))).tolist(), tahmin=t.tolist())
            return r
        R3 = dict(n=len(X3), sinif_n={classes[c]: int((Y3 == c).sum()) for c in range(15)}, az_siniflar=[classes[c] for c in az],
                  kopya=int(kopya3.sum()), kopya_rms5=int((rms3 <= 5).sum()), kopya_dhash5=int((dham3 <= 5).sum()),
                  kopya_sinif={classes[c]: int(((Y3 == c) & kopya3).sum()) for c in range(15)},
                  brinjal_mor_n=int(mor3.sum()), brinjal_diger_n=int((bri3 & ~mor3).sum()))
        mA = SebzeCNN().to(device); mA.load_state_dict(torch.load(os.path.join(PROJE_DIR, "sebze_model.pth"), map_location=device))
        R3["A"] = olc3(olasilik(mA, X3, IMG, "kendi"))
        yeni = SONUC["gelistirme2"]["yeni_secilen"]
        olculecek = {"E": [os.path.join(PROJE_DIR, "data", f"final_E_seed{s}.pth") for s in SEEDS]}
        if yeni != "E":
            olculecek[yeni] = [os.path.join(PROJE_DIR, "data", f"final2_{yeni}_seed{s}.pth") for s in SEEDS]
        R3["modeller"] = list(olculecek)
        for kod, yollar in olculecek.items():
            R3[kod] = {}
            for s, yol in zip(SEEDS, yollar):
                m = MODEL_FN[kod]().to(device); m.load_state_dict(torch.load(yol, map_location=device))
                R3[kod][str(s)] = olc3(olasilik(m, X3, S224, "imagenet"))
            for k in ["acc", "dengeli", "dengeli_az_haric", "acc_kopyasiz", "dengeli_kopyasiz"]:
                v = [R3[kod][s][k] for s in R3[kod]]; R3[f"{kod}_{k}_ort"], R3[f"{kod}_{k}_std"] = float(np.mean(v)), float(np.std(v))
            R3[f"{kod}_sinif_ort"] = {c: float(np.mean([R3[kod][s]["sinif"][c] for s in R3[kod]])) for c in classes}
        SONUC["final_test_2"] = R3; kaydet()

        en_son = yeni
        fig, axs = plt.subplots(2, 1, figsize=(12, 15))
        for ax, (bas, cm) in zip(axs, [("Eski model (sifirdan CNN)", R3["A"]["cm"]), (f"Model {en_son} (seed 0)", R3[en_son]["0"]["cm"])]):
            cm = np.array(cm)
            ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(15)); ax.set_xticklabels(classes, rotation=90)
            ax.set_yticks(range(15)); ax.set_yticklabels([f"{classes[c]} (n={cm[c].sum()})" for c in range(15)])
            for i in range(15):
                for j in range(15):
                    if cm[i, j]:
                        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black")
            ax.set_xlabel("Tahmin"); ax.set_title(bas)
        for ax in axs: ax.set_ylabel("Gercek sinif (final test 2)")
        plt.tight_layout(); plt.savefig(os.path.join(PROJE_DIR, "final2_karisiklik.png"), dpi=110, bbox_inches="tight"); plt.close()
        print("Kaydedildi: final2_karisiklik.png")

        print(f">>> {R3['n']} goruntu, 15 sinif | egitime cok benzeyen: {R3['kopya']} | n<10 siniflar: {R3['az_siniflar']}")
        print(f"    {'':26s} {'genel':>8s} {'dengeli':>8s} {'n<10 haric':>11s} {'kopyasiz genel':>15s} {'kopyasiz dengeli':>17s}")
        print(f"    {'A (eski SebzeCNN)':26s} %{R3['A']['acc']*100:6.1f} %{R3['A']['dengeli']*100:6.1f} %{R3['A']['dengeli_az_haric']*100:9.1f}"
              f" %{R3['A']['acc_kopyasiz']*100:13.1f} %{R3['A']['dengeli_kopyasiz']*100:15.1f}")
        for kod in olculecek:
            print(f"    {kod + ' (3 seed ort.)':26s} %{R3[kod+'_acc_ort']*100:6.1f} %{R3[kod+'_dengeli_ort']*100:6.1f} %{R3[kod+'_dengeli_az_haric_ort']*100:9.1f}"
                  f" %{R3[kod+'_acc_kopyasiz_ort']*100:13.1f} %{R3[kod+'_dengeli_kopyasiz_ort']*100:15.1f}   (std genel %{R3[kod+'_acc_std']*100:.1f}, dengeli %{R3[kod+'_dengeli_std']*100:.1f})")
        for c in classes:
            print(f"      {c:13s} n={R3['sinif_n'][c]:4d} (kopya {R3['kopya_sinif'][c]:2d}) | A %{R3['A']['sinif'][c]*100:5.1f} | "
                  + " | ".join(f"{kod} %{R3[kod+'_sinif_ort'][c]*100:5.1f}" for kod in olculecek))


# ---------- Bolum 11-12 ortak araclari ----------
if CALISTIR["gelistirme3"] or CALISTIR["ft3_on_kontrol"] or CALISTIR["final_test_3"]:
    from PIL import Image, ImageOps
    def exif_yukle(yol):                # telefon fotografi: EXIF yon etiketi uygulanir (Bolum 10 ile ayni)
        with open(yol, "rb") as f:
            return ImageOps.exif_transpose(Image.open(f)).convert("RGB")
    def ft_oku(klasor, onbellek_adi):
        """data/<...>/<bizim sinif>/<kaynak>__<dosya>.jpg -> uint8 224x224 tensorler (EXIF + Resize, Bolum 10 ile ayni)."""
        yol = os.path.join(PROJE_DIR, "data", f"onbellek_{onbellek_adi}_224.pt")
        if os.path.exists(yol):
            d = torch.load(yol); return d["X"], d["Y"], d["dosya"]
        ds = datasets.ImageFolder(klasor, transforms.Compose([transforms.Resize((S224, S224)), transforms.PILToTensor()]), loader=exif_yukle)
        X = torch.stack([x for x, _ in ds]); Y = torch.tensor([classes.index(ds.classes[t]) for t in ds.targets])
        dosya = [os.path.relpath(f, klasor).replace(os.sep, "/") for f, _ in ds.samples]
        torch.save(dict(X=X, Y=Y, dosya=dosya), yol)
        return X, Y, dosya
    def _dh(X):
        g = F.interpolate(X.float().mean(1, keepdim=True), size=(8, 9), mode="area")
        return (g[..., 1:] > g[..., :-1]).flatten(1).float()
    def _kucuk(X):
        return F.interpolate(X.float(), size=32, mode="area").flatten(1)
    def kopya_bul(X, R):
        """egitime_kopya'nin genel hali: X'teki her goruntu icin R kumesindeki en yakin goruntu (ayni kural: RMS<=5 veya dHash<=5)."""
        k_r = torch.cat([_kucuk(R[k:k+2000].to(device)) for k in range(0, len(R), 2000)])
        h_r = torch.cat([_dh(R[k:k+2000].to(device)) for k in range(0, len(R), 2000)])
        rms, dham = [], []
        for k in range(0, len(X), 500):
            xb = X[k:k+500].to(device)
            rms.append(torch.cdist(_kucuk(xb), k_r).min(1).values / math.sqrt(32 * 32 * 3))
            h = _dh(xb); dham.append((h @ (1 - h_r).T + (1 - h) @ h_r.T).min(1).values)
        rms, dham = torch.cat(rms).cpu(), torch.cat(dham).cpu()
        del k_r, h_r; torch.cuda.empty_cache()
        return (rms <= 5) | (dham <= 5), rms, dham
    def dengeli_dogruluk(p, Y, maske=None):
        d = (p.argmax(1).cpu() == Y)
        if maske is not None:
            d, Y = d[maske], Y[maske]
        return float(np.mean([d[Y == c].float().mean().item() for c in sorted(set(Y.tolist()))]))

    TTA_OLCEKLER = (224, 256, 384, 480, 640)
    @torch.no_grad()
    def olasilik_cok_olcek(model, X, parca=16):
        """Cok olcekli test-zamani augmentation (Ders 6 s.74, ResNet tarifi): 5 olcek x (4 kose + merkez 224 kirpma) x ayna
        = 50 gorunum, softmax ortalamasi. Goruntulerimiz 224x224 tutuldugu icin buyuk olcekler yukari ornekleme ile elde edilir."""
        model.eval(); out = []
        for k in range(0, len(X), parca):
            x = on_isle(X[k:k+parca].to(device), S224, "imagenet")
            p = 0
            for s_ in TTA_OLCEKLER:
                xs = x if s_ == S224 else F.interpolate(x, size=(s_, s_), mode="bilinear", align_corners=False)
                o = s_ - S224
                kirp = [xs[:, :, y0:y0 + S224, x0:x0 + S224] for y0, x0 in [(0, 0), (0, o), (o, 0), (o, o), (o // 2, o // 2)]]
                v = torch.cat(kirp + [c.flip(3) for c in kirp])
                p = p + model(v).softmax(1).view(10, len(x), -1).sum(0)
            out.append((p / (10 * len(TTA_OLCEKLER))).cpu())
        return torch.cat(out)
    def gelistirme_verisi():
        """Gelistirme setleri: Kaggle (Bolum 8, kopyasiz) ve final test 2 (Bolum 10)."""
        Xk, Yk, _ = klasor_oku(os.path.join(PROJE_DIR, "data", "final_dis_test"))
        Xf2, Yf2, _ = ft_oku(os.path.join(PROJE_DIR, "data", "final_test_2"), "ft2")
        return Xk, Yk, egitime_kopya(Xk)[0], Xf2, Yf2

# =============================================================
# BOLUM 11: GELISTIRME TURU 3 (final test 3'ten once)
# Final test 2 (Bolum 10) olculup raporlandiktan sonra gelistirme setidir. Kural, adaylar ve degerlendirme
# secenekleri data/final_test_3_esleme.json'a egitimden ve test 3 indirilmeden once yazildi:
#   puan = (Fruits-360 dengeli + Kaggle kopyasiz dengeli + final test 2 dengeli) / 3, val >= %99.0.
#   Adaylar (hepsi H gibi tam donuk): J ResNet101, K ResNet152, L ResNet50 internet olcekli on-egitim, M VGG16.
#   En iyi aday H'yi seed 0'da gecerse 3 seed; 3 seed ortalamasi H'yi gecerse yeni model olur.
#   Sonra secilen modelde sirayla: 3 seed toplulugu (D7 s.3), cok olcekli TTA (D6 s.74); puani artirirsa kullanilir.
# =============================================================
if CALISTIR["gelistirme3"]:
    print("#" * 70); print("# BOLUM 11: GELISTIRME TURU 3 (Fruits-360 + Kaggle + final test 2 = gelistirme)"); print("#" * 70)
    Xtr, Xva, Xte = Xtr.cpu(), Xva.cpu(), Xte.cpu(); torch.cuda.empty_cache()
    G3 = SONUC.setdefault("gelistirme3", {})
    G3["protokol"] = ("Final test 2 (Bolum 10) olculup raporlandiktan sonra gelistirme setine donustu. Puan = (Fruits-360 + Kaggle kopyasiz "
                      "+ final test 2) sinif-dengeli ortalamasi, val >= %99.0. Kural, adaylar ve degerlendirme secenekleri egitimden once "
                      "data/final_test_3_esleme.json'a yazildi.")
    Xk, Yk, kopya_k, Xf2, Yf2 = gelistirme_verisi()
    GV = {"val": X2va, "f360": X360, "kaggle": Xk, "ft2": Xf2}
    print(f"Gelistirme: Fruits-360 {len(X360)} | Kaggle {len(Xk)} (kopyasiz {int((~kopya_k).sum())}) | final test 2 {len(Xf2)}")

    def olasiliklar(model, tta=False):
        return {ad: (olasilik_cok_olcek(model, X) if tta else olasilik(model, X, S224, "imagenet").cpu()) for ad, X in GV.items()}
    def puanla(P):
        r = dict(val=(P["val"].argmax(1) == Y2va).float().mean().item(), f360=dengeli_dogruluk(P["f360"], Y360),
                 kaggle=dengeli_dogruluk(P["kaggle"], Yk, ~kopya_k), ft2=dengeli_dogruluk(P["ft2"], Yf2))
        r["puan"] = (r["f360"] + r["kaggle"] + r["ft2"]) / 3
        return r
    def ortala(Ps):
        return {ad: torch.stack([P[ad] for P in Ps]).mean(0) for ad in Ps[0]}
    def yaz(kod, r):
        print(f"    {kod}: val %{r['val']*100:.2f} | Fruits-360 %{r['f360']*100:.1f} | Kaggle %{r['kaggle']*100:.1f} | "
              f"final test 2 %{r['ft2']*100:.1f} | PUAN {r['puan']*100:.2f}")
    def yukle_kod(kod, yol):
        m = MODEL_FN[kod]().to(device); m.load_state_dict(torch.load(yol, map_location=device)); return m

    # taban: H (Bolum 9'un secilen modeli), 3 seed yeni puanla
    G3.setdefault("H", {}); P_tek = {"H": {}}
    for s in SEEDS:
        P_tek["H"][s] = olasiliklar(yukle_kod("H", os.path.join(PROJE_DIR, "data", f"final2_H_seed{s}.pth")))
        G3["H"][str(s)] = puanla(P_tek["H"][s]); yaz(f"H seed {s}", G3["H"][str(s)])
    G3["H_puan_ort"] = float(np.mean([G3["H"][s]["puan"] for s in G3["H"]])); kaydet()

    adaylar3 = [("J", "J - ResNet101 tam donuk + son katman"), ("K", "K - ResNet152 tam donuk + son katman"),
                ("L", "L - ResNet50 (internet olcekli on-egitim) tam donuk + son katman"),
                ("M", "M - VGG16 tam donuk (iki FC-4096 dahil) + son katman")]
    cfg3 = dict(epochs=10, lr=1e-3)                       # H ile ayni ayar; gelistirme setine gore ayarlanmadi
    G3.setdefault("adaylar", {})
    for kod, ad in adaylar3:
        yol = os.path.join(PROJE_DIR, "data", f"aday_{kod}_seed0.pth")
        if kod not in G3["adaylar"] or not os.path.exists(yol):
            model, r = egit2(ad, MODEL_FN[kod], S224, "imagenet", "temel", **cfg3)
            torch.save(model.state_dict(), yol)
            G3["adaylar"][kod] = dict(ad=ad, hist=r["hist"], best_epoch=r["best_epoch"], sure=r["sure"], params=r["params"],
                                      **puanla(olasiliklar(model)))
            del model; torch.cuda.empty_cache(); kaydet()
        yaz(kod, G3["adaylar"][kod])

    uygun = {k: v for k, v in G3["adaylar"].items() if v["val"] >= 0.99}
    en_iyi = max(uygun, key=lambda k: uygun[k]["puan"]) if uygun else None
    G3["seed0_en_iyi"] = en_iyi
    yeni = "H"
    if en_iyi and uygun[en_iyi]["puan"] > G3["H"]["0"]["puan"]:
        print(f">>> {en_iyi} seed 0'da H'yi gecti ({uygun[en_iyi]['puan']*100:.2f} > {G3['H']['0']['puan']*100:.2f}); 3 seed ile dogrulaniyor.")
        S3 = G3.setdefault("seeds", {}).setdefault(en_iyi, {}); P_tek[en_iyi] = {}
        for s in SEEDS:
            yol = os.path.join(PROJE_DIR, "data", f"final3_{en_iyi}_seed{s}.pth")
            if os.path.exists(yol):
                m = yukle_kod(en_iyi, yol)
            elif s == 0:
                m = yukle_kod(en_iyi, os.path.join(PROJE_DIR, "data", f"aday_{en_iyi}_seed0.pth")); torch.save(m.state_dict(), yol)
            else:
                m, _ = egit2(f"{en_iyi} - seed {s}", MODEL_FN[en_iyi], S224, "imagenet", "temel", seed=s, **cfg3)
                torch.save(m.state_dict(), yol)
            P_tek[en_iyi][s] = olasiliklar(m)
            S3[str(s)] = puanla(P_tek[en_iyi][s]); kaydet(); yaz(f"{en_iyi} seed {s}", S3[str(s)])
            del m; torch.cuda.empty_cache()
        ort = float(np.mean([S3[s]["puan"] for s in S3]))
        G3[f"{en_iyi}_puan_ort"] = ort
        print(f">>> 3 seed ortalama puan: {en_iyi} {ort*100:.2f} | H {G3['H_puan_ort']*100:.2f}")
        if ort > G3["H_puan_ort"]:
            yeni = en_iyi
    else:
        print(">>> Hicbir aday seed 0'da H'yi gecemedi.")
    G3["yeni_secilen"] = yeni
    print(f">>> MODEL SECIMI: {yeni}")
    yollar = [os.path.join(PROJE_DIR, "data", f"{'final2' if yeni == 'H' else 'final3'}_{yeni}_seed{s}.pth") for s in SEEDS]

    # degerlendirme secenekleri (sirayla, on kayittaki kural)
    tek = [puanla(P_tek[yeni][s]) for s in SEEDS]
    tek_ort = float(np.mean([r["puan"] for r in tek]))
    r_top = puanla(ortala([P_tek[yeni][s] for s in SEEDS]))
    topluluk = r_top["val"] >= 0.99 and r_top["puan"] > tek_ort
    G3["topluluk"] = dict(r_top, tek_puan_ort=tek_ort, kullan=topluluk); kaydet()
    print(f">>> 1) Topluluk (3 seed): puan {r_top['puan']*100:.2f} (tek seed ortalamasi {tek_ort*100:.2f}), val %{r_top['val']*100:.2f} -> "
          f"{'KULLANILACAK' if topluluk else 'kullanilmayacak'}")
    P_tta = {}
    for s, yol in zip(SEEDS, yollar):
        on = os.path.join(PROJE_DIR, "data", f"tta_gelistirme_{yeni}_seed{s}.pt")   # uzun hesap: kesilirse kaldigi yerden
        if os.path.exists(on):
            P_tta[s] = torch.load(on); print(f"    TTA seed {s}: diskten"); continue
        m = yukle_kod(yeni, yol); t0 = time.time()
        P_tta[s] = olasiliklar(m, tta=True); print(f"    TTA seed {s}: {time.time()-t0:.0f} sn")
        torch.save(P_tta[s], on)
        del m; torch.cuda.empty_cache()
    if topluluk:
        r_tta = puanla(ortala([P_tta[s] for s in SEEDS])); taban = r_top["puan"]
        tta = r_tta["val"] >= 0.99 and r_tta["puan"] > taban
        G3["tta"] = dict(r_tta, taban=taban, kullan=tta)
    else:
        rs = [puanla(P_tta[s]) for s in SEEDS]; taban = tek_ort
        r_tta = dict(val=float(np.mean([r["val"] for r in rs])), puan=float(np.mean([r["puan"] for r in rs])),
                     seedler=rs, val_min=min(r["val"] for r in rs))
        tta = r_tta["val_min"] >= 0.99 and r_tta["puan"] > taban
        G3["tta"] = dict(r_tta, taban=taban, kullan=tta)
    print(f">>> 2) Cok olcekli TTA: puan {r_tta['puan']*100:.2f} (taban {taban*100:.2f}), val %{r_tta['val']*100:.2f} -> "
          f"{'KULLANILACAK' if tta else 'kullanilmayacak'}")
    G3["son_hal"] = dict(model=yeni, topluluk=topluluk, tta=tta, dosyalar=[os.path.relpath(y, PROJE_DIR) for y in yollar])
    kaydet()

    # olcum (karar yok): kendi test setimiz ve bozulma testi
    P_te = {}
    for s, yol in zip(SEEDS, yollar):
        m = yukle_kod(yeni, yol)
        on = os.path.join(PROJE_DIR, "data", f"tta_test_{yeni}_seed{s}.pt")
        if tta and os.path.exists(on):
            P_te[s] = torch.load(on)
        else:
            P_te[s] = olasilik_cok_olcek(m, X2te) if tta else olasilik(m, X2te, S224, "imagenet").cpu()
            if tta:
                torch.save(P_te[s], on)
        if s == 0:
            G3["bozulma_seed0"] = bozulma_olc(m, X2te, Y2te, S224, "imagenet")
        del m; torch.cuda.empty_cache()
    G3["test_tek"] = [(P_te[s].argmax(1) == Y2te).float().mean().item() for s in SEEDS]
    G3["test_son_hal"] = ((ortala([{"t": P_te[s]} for s in SEEDS])["t"].argmax(1) == Y2te).float().mean().item()
                          if topluluk else float(np.mean(G3["test_tek"])))
    if yeni != "H":
        import shutil
        for s, yol in zip(SEEDS, yollar):
            shutil.copy(yol, os.path.join(PROJE_DIR, f"sebze_model_final3{'' if s == 0 else f'_seed{s}'}.pth"))
        print("Kaydedildi: sebze_model_final3.pth (+ seed1, seed2)")
    kaydet()
    print(f">>> SON HAL: model {yeni}, topluluk {'evet' if topluluk else 'hayir'}, TTA {'evet' if tta else 'hayir'} | "
          f"kendi test %{G3['test_son_hal']*100:.2f} (tek seedler {[round(x*100, 2) for x in G3['test_tek']]}) | "
          f"bozulma ortalamasi (seed 0) %{G3['bozulma_seed0']['ortalama']*100:.1f}")

# =============================================================
# BOLUM 12: FINAL TEST 3 - Grocery Store (FT3a, 8 sinif) + BanglaVeg (FT3b, 7 sinif), BIR KEZ
# data/final_test_3/{grocery,banglaveg}/<bizim sinif>/<kaynak sinif>__<dosya> ; esleme, olcumler ve modeller
# data/final_test_3_esleme.json'a veri indirilmeden once yazildi. Hicbir karar bu sonuca gore verilmez.
# 'ft3_on_kontrol' modelsiz on kontroldur (EXIF, kopya); 'final_test_3' tek olcumdur.
# =============================================================
if CALISTIR["ft3_on_kontrol"] or CALISTIR["final_test_3"]:
    FT3 = os.path.join(PROJE_DIR, "data", "final_test_3")
    FT3_SETLER = {"grocery": "FT3a Grocery Store", "banglaveg": "FT3b BanglaVeg"}
    if not all(os.path.isdir(os.path.join(FT3, k)) for k in FT3_SETLER):
        print("\n>>> BOLUM 12: data/final_test_3 eksik; atlandi.")
        CALISTIR["ft3_on_kontrol"] = CALISTIR["final_test_3"] = False
    else:
        V3 = {k: ft_oku(os.path.join(FT3, k), f"ft3_{k}") for k in FT3_SETLER}

if CALISTIR["ft3_on_kontrol"]:
    print("#" * 70); print("# BOLUM 12a: FINAL TEST 3 ON KONTROL (model yok)"); print("#" * 70)
    Xk, Yk, _, Xf2, _ = gelistirme_verisi()
    OK3 = {}
    for k, (X, Y, dosya) in V3.items():
        diger = V3["banglaveg" if k == "grocery" else "grocery"][0]
        ref = {"egitim": X2tr, "fruits360": X360, "kaggle": Xk, "final_test_2": Xf2, "diger_ft3": diger}
        sonuc = {ad: kopya_bul(X, R) for ad, R in ref.items()}
        kopya = torch.stack([v[0] for v in sonuc.values()]).any(0)
        yon = []
        for f in dosya:
            with Image.open(os.path.join(FT3, k, f)) as im:
                yon.append(int(im.getexif().get(274, 1)))
        OK3[k] = dict(n=len(X), sinif_n={classes[c]: int((Y == c).sum()) for c in sorted(set(Y.tolist()))},
                      kopya=int(kopya.sum()), kopya_liste=[dosya[i] for i in torch.where(kopya)[0].tolist()],
                      kopya_kaynak={ad: int(v[0].sum()) for ad, v in sonuc.items()},
                      en_kucuk_rms={ad: round(float(v[1].min()), 2) for ad, v in sonuc.items()},
                      en_kucuk_dhash={ad: int(v[2].min()) for ad, v in sonuc.items()},
                      exif_yon={str(y): yon.count(y) for y in sorted(set(yon))})
        print(f"    {FT3_SETLER[k]}: {len(X)} goruntu | kopya {OK3[k]['kopya']} {OK3[k]['kopya_kaynak']} | "
              f"en kucuk RMS {OK3[k]['en_kucuk_rms']} | en kucuk dHash {OK3[k]['en_kucuk_dhash']} | EXIF yon {OK3[k]['exif_yon']}")
        torch.save(kopya, os.path.join(PROJE_DIR, "data", f"ft3_{k}_kopya.pt"))
    SONUC["ft3_on_kontrol"] = OK3; kaydet()

if CALISTIR["final_test_3"]:
    if "son_hal" not in SONUC.get("gelistirme3", {}) or "ft3_on_kontrol" not in SONUC:
        print("\n>>> BOLUM 12: once Bolum 11 ve on kontrol tamamlanmali; atlandi.")
    else:
        print("#" * 70); print("# BOLUM 12: FINAL TEST 3 (bir kez)"); print("#" * 70)
        SH = SONUC["gelistirme3"]["son_hal"]; yeni = SH["model"]
        K3 = {k: torch.load(os.path.join(PROJE_DIR, "data", f"ft3_{k}_kopya.pt")) for k in FT3_SETLER}
        def olc_ft3(p, k):
            X, Y, dosya = V3[k]; kopya = K3[k]
            t = p.argmax(1).cpu(); d = (t == Y); temiz = ~kopya
            siniflar = sorted(set(Y.tolist()))
            sinif = {classes[c]: d[Y == c].float().mean().item() for c in siniflar}
            sk = {classes[c]: d[(Y == c) & temiz].float().mean().item() for c in siniflar if ((Y == c) & temiz).any()}
            ince_ad = [f.split("/")[-1].split("__")[0] for f in dosya]
            ince = {a: d[torch.tensor([x == a for x in ince_ad]) & temiz].float().mean().item() for a in sorted(set(ince_ad))}
            r = dict(acc=d.float().mean().item(), dengeli=float(np.mean(list(sinif.values()))), sinif=sinif,
                     acc_kopyasiz=d[temiz].float().mean().item(), dengeli_kopyasiz=float(np.mean(list(sk.values()))),
                     sinif_kopyasiz=sk, ince_kopyasiz=ince,
                     cm=confusion_matrix(Y, t, labels=list(range(15))).tolist(), tahmin=t.tolist())
            if "Papaya" in sk:
                r["dengeli_kopyasiz_papayasiz"] = float(np.mean([v for c, v in sk.items() if c != "Papaya"]))
            return r
        def olc_hepsi(P):
            """P: {set: softmax olasiliklari}. Asil sonuc her set icin kopyasiz sinif-dengeli; ozet = ikisinin ortalamasi."""
            r = {k: olc_ft3(P[k], k) for k in FT3_SETLER}
            r["ozet"] = float(np.mean([r[k]["dengeli_kopyasiz"] for k in FT3_SETLER]))
            return r
        def olasiliklar3(m, boyut=S224, norm="imagenet", tta=False):
            return {k: (olasilik_cok_olcek(m, V3[k][0]) if tta else olasilik(m, V3[k][0], boyut, norm).cpu()) for k in FT3_SETLER}
        R = dict(on_kontrol=SONUC["ft3_on_kontrol"], son_hal=SH)
        mA = SebzeCNN().to(device); mA.load_state_dict(torch.load(os.path.join(PROJE_DIR, "sebze_model.pth"), map_location=device))
        R["A"] = olc_hepsi(olasiliklar3(mA, IMG, "kendi"))
        olculecek = {"E": [f"data/final_E_seed{s}.pth" for s in SEEDS], "H": [f"data/final2_H_seed{s}.pth" for s in SEEDS]}
        if yeni != "H":
            olculecek[yeni] = SH["dosyalar"]
        R["modeller"] = list(olculecek); P_son = []
        for kod, ylar in olculecek.items():
            R[kod] = {}
            for s, yol in zip(SEEDS, ylar):
                m = MODEL_FN[kod]().to(device); m.load_state_dict(torch.load(os.path.join(PROJE_DIR, yol), map_location=device))
                P = olasiliklar3(m)
                R[kod][str(s)] = olc_hepsi(P)
                if kod == yeni and (SH["topluluk"] or SH["tta"]):
                    P_son.append(olasiliklar3(m, tta=True) if SH["tta"] else P)
                del m; torch.cuda.empty_cache()
            for k in FT3_SETLER:
                for a in ["acc_kopyasiz", "dengeli_kopyasiz"]:
                    v = [R[kod][s][k][a] for s in R[kod]]
                    R[f"{kod}_{k}_{a}_ort"], R[f"{kod}_{k}_{a}_std"] = float(np.mean(v)), float(np.std(v))
                R[f"{kod}_{k}_sinif_ort"] = {c: float(np.mean([R[kod][s][k]["sinif_kopyasiz"][c] for s in R[kod]]))
                                             for c in R[kod]["0"][k]["sinif_kopyasiz"]}
            v = [R[kod][s]["ozet"] for s in R[kod]]; R[f"{kod}_ozet_ort"], R[f"{kod}_ozet_std"] = float(np.mean(v)), float(np.std(v))
        if P_son:      # secilen son hal: topluluk ve/veya TTA (Bolum 11'in kurallarina gore)
            if SH["topluluk"]:
                R["son"] = olc_hepsi({k: torch.stack([P[k] for P in P_son]).mean(0) for k in FT3_SETLER})
            else:                  # yalnizca TTA: her seed ayri, ortalamasi
                rs = [olc_hepsi(P) for P in P_son]
                R["son_seedler"] = rs
                R["son"] = dict(ozet=float(np.mean([r["ozet"] for r in rs])),
                                **{k: dict(acc_kopyasiz=float(np.mean([r[k]["acc_kopyasiz"] for r in rs])),
                                           dengeli_kopyasiz=float(np.mean([r[k]["dengeli_kopyasiz"] for r in rs])),
                                           cm=rs[0][k]["cm"]) for k in FT3_SETLER})
        SONUC["final_test_3"] = R; kaydet()

        # karisiklik matrisi: secilen son hal (yoksa yeni modelin seed 0'i)
        fig, axs = plt.subplots(2, 1, figsize=(12, 10))
        for ax, k in zip(axs, FT3_SETLER):
            cm = np.array(R["son"][k]["cm"] if "son" in R and "cm" in R["son"][k] else R[yeni]["0"][k]["cm"])
            satir = [c for c in range(15) if cm[c].sum() > 0]; cm = cm[satir]
            ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1, aspect="auto")
            ax.set_xticks(range(15)); ax.set_xticklabels(classes, rotation=90)
            ax.set_yticks(range(len(satir))); ax.set_yticklabels([f"{classes[c]} (n={cm[i].sum()})" for i, c in enumerate(satir)])
            for i in range(len(satir)):
                for j in range(15):
                    if cm[i, j]:
                        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black")
            ax.set_xlabel("Tahmin (15 sinif)"); ax.set_ylabel("Gercek sinif"); ax.set_title(FT3_SETLER[k])
        plt.tight_layout(); plt.savefig(os.path.join(PROJE_DIR, "final3_karisiklik.png"), dpi=110, bbox_inches="tight"); plt.close()
        print("Kaydedildi: final3_karisiklik.png")

        print(f"    {'':24s} " + " ".join(f"{FT3_SETLER[k]:>26s}" for k in FT3_SETLER) + f" {'ozet':>8s}")
        print(f"    {'A (eski SebzeCNN)':24s} " + " ".join(f"%{R['A'][k]['dengeli_kopyasiz']*100:24.1f}" for k in FT3_SETLER) + f" %{R['A']['ozet']*100:6.1f}")
        for kod in olculecek:
            print(f"    {kod + ' (3 seed ort.)':24s} " + " ".join(f"%{R[f'{kod}_{k}_dengeli_kopyasiz_ort']*100:15.1f} +- {R[f'{kod}_{k}_dengeli_kopyasiz_std']*100:4.1f}"
                                                          for k in FT3_SETLER) + f" %{R[f'{kod}_ozet_ort']*100:6.1f}")
        if "son" in R:
            print(f"    {'SON HAL':24s} " + " ".join(f"%{R['son'][k]['dengeli_kopyasiz']*100:24.1f}" for k in FT3_SETLER) + f" %{R['son']['ozet']*100:6.1f}")


print("\nTUM ISLEMLER TAMAMLANDI. Sayisal sonuclar: sonuclar.json")
