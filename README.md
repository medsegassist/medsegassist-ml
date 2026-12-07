# MedSegAssist — Organ-guided pathology segmentation

AI Changemakers Capstone · Team 8

Эмнэлгийн 4 төрлийн зураг (рентген, CT, MRI, хэт авиан) дээр өвчлөлийг сегментаци хийх 2 шаттай систем:

1. **Эрхтэн олох:** pretrained загвар (TotalSegmentator, HybridGNet) эсвэл өөрсдийн fine-tune хийсэн U-Net.
2. **Өвчлөл олох:** U-Net (ResNet34, ImageNet pretrained) нь **зураг + эрхтний маск** (2 суваг) хардаг.

Үүнийг зөвхөн зураг хардаг **baseline**-тай яг ижил нөхцөлд, өвчтөнөөр хуваасан тест дээр харьцуулсан.

> **Апп хийх хүнд:** зөвхөн 4 `*_mc_guided.pt` загвар хэрэгтэй, [Загварууд](#загварууд) хэсгийг үзнэ үү.

> Энэ бол эмчид туслах судалгааны прототип, онош тавих төхөөрөмж биш.

## Үр дүн (тест өгөгдөл)

Олон ангиллын дундаж Dice:

| Зураг | Baseline | Organ-guided |
|---|---|---|
| CT (9 төрлийн хавдар) | 0.282 | **0.376** |
| MRI (BraTS 3 бүс) | 0.580 | **0.583** |
| Хэт авиан (хоргүй/хортой) | **0.431** | 0.400 |
| Рентген (13 өвчин) | **0.196** | 0.166 |

CT, хавдар бий/үгүй: Dice 0.450 → **0.543**, IoU 0.290 → **0.372**.

Өвчлөл бий/үгүй, зураг бүрээр тооцоолсон хэмжүүрүүд (`results/test_summary.csv`):

| Зураг | Загвар | Dice | Sensitivity | Specificity |
|---|---|---|---|---|
| CT | baseline / organ-guided | 0.512 / **0.565** | 0.543 / **0.631** | **0.805** / 0.782 |
| Хэт авиан | baseline / organ-guided | 0.696 / 0.695 | 0.812 / 0.812 | 0.833 / **1.000**\* |
| MRI | baseline / organ-guided | **0.873** / 0.870 | **0.901** / 0.878 | 0.958 / **0.979** |
| Рентген | baseline / organ-guided | **0.661** / 0.640 | **0.885** / 0.825 | 0.687 / **0.718** |

\* Ердөө 18 өвчлөлгүй зураг дээр тооцоологдсон.

![Dice](results/charts/01_dice_compare.png)
![Specificity](results/charts/02_specificity_compare.png)
![CT per cancer](results/charts/03_ct_per_cancer.png)
![Loss](results/charts/04_loss_curves.png)

## Бүтэц

```
notebooks/
  01_Data_Prep_Xray_CT_MRI.ipynb       өгөгдөл цуглуулах (Colab)
  02_Organ_Segmentation.ipynb          эрхтэн: HybridGNet, TotalSegmentator, MRI (Colab)
  03_Ultrasound_Organ_Segmentation.ipynb  хэт авианы эрхтэн, U-Net fine-tuning (Colab)
  05_Pathology_Training.ipynb          өвчлөл: baseline vs organ-guided, 8 сургалт (Kaggle, T4)
  06_Test.ipynb                        тест: Dice, Sensitivity, Specificity, демо зураг (Kaggle)
  09_Test_Own_Image.ipynb              гаднаас зураг оруулж турших, my_image() (Kaggle)
inference.py                           backend-д ашиглах: analyze(зураг, төрөл)
app.py                                 бэлэн API: POST /predict
demo.ipynb                             Colab дээр өөрийн зураг турших
results/
  results_ct.csv, results_mc.csv       05-ын үр дүн
  test_summary.csv                     06-ын үр дүн
  names.json                           ангиллын нэрс (апп-д хэрэгтэй)
  charts/                              графикууд
  demo/                                тестийн жишээ зургууд
  history/                             epoch бүрийн loss
```

05, 06, 09 notebook нь Kaggle дээр ажилласан хувилбар бөгөөд output-ууд нь хадгалагдсан. 03 notebook-ийн зурган output-ыг файлын хэмжээг багасгахын тулд хассан. 02 notebook нь кодын хувилбар бөгөөд Colab дээр ажиллуулахдаа үргэлжлүүлэх логик нэмж ажиллуулсан.

## Backend-д ашиглах (`inference.py`)

Хэрэглэгч зөвхөн **зураг + төрөл** өгнө. Эрхтний маскийг систем өөрөө гаргана (рентген: PSPNet, CT: TotalSegmentator, MRI/хэт авиан: босго), дараа нь organ-guided загвар өвчлөлийг олно. Загварууд анх дуудахад Release-ээс `models/` руу автоматаар татагдана.

```python
from inference import analyze, load_all

load_all()
r = analyze('зураг.png', 'xray', out='result.png')
r = analyze('ct.nii.gz', 'ct', organ='элэг', out='result.png')
```

- `out`: 09 notebook-тэй ижил үр дүнгийн зураг (PNG).
- Буцаах утга: `[{"mn": "Хаван", "score": 0.95, "where": "Тархи, дунд хэсэг", "organ_pct": 3.2}, ...]`, хамгийн ихдээ 5 илрүүлэлт.
- Буруу зураг (өнгөт зураг, уншигдахгүй файл, уушги/тархи/сканы талбай олдохгүй) бол `ValueError` Монгол мессежтэй шиднэ. Backend үүнийг хэрэглэгчид харуулна.
- Төрлийг хэрэглэгч сонгоно (`xray`, `ct`, `mri`, `us`). Систем зургийн төрлийг өөрөө таньдаггүй.
- CT нь зөвхөн `.nii` / `.nii.gz`, CPU дээр 1 минут орчим. Бусад нь хэдхэн секунд.

Бэлэн API (`app.py`):

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

`POST /predict` — form-data: `file` (зураг), `kind` (`xray` / `ct` / `mri` / `us`), `organ` (зөвхөн CT, жишээ нь `элэг`). Хариу: `{"findings": [...], "image": "<base64 PNG>"}`. Буруу зураг бол 400 ба Монгол мессеж. Туршихдаа `http://localhost:8000/docs`.

Colab дээр турших: `demo.ipynb`.

## Загварууд

Загварын жин 98 MB тус бүр тул **[Releases](../../releases)** хэсэгт байршсан.

### ✅ Апп-д ашиглах загварууд (эдгээрийг л ашиглана)

| Зураг | Эмгэг олох загвар (манайх) | Эрхтэн олох (автоматаар) | Юу олох вэ |
|---|---|---|---|
| CT | [`unet_ct_mc_guided.pt`](https://github.com/medsegassist/medsegassist-ml/releases/download/v1.0-models/unet_ct_mc_guided.pt) | TotalSegmentator | 9 төрлийн хавдар |
| Рентген | [`unet_xray_mc_guided.pt`](https://github.com/medsegassist/medsegassist-ml/releases/download/v1.0-models/unet_xray_mc_guided.pt) | torchxrayvision PSPNet | 13 өвчин |
| MRI | [`unet_mri_mc_guided.pt`](https://github.com/medsegassist/medsegassist-ml/releases/download/v1.0-models/unet_mri_mc_guided.pt) | босго (тархи) | хаван, идэвхгүй/идэвхтэй хавдар |
| Хэт авиан | [`unet_us_mc_guided.pt`](https://github.com/medsegassist/medsegassist-ml/releases/download/v1.0-models/unet_us_mc_guided.pt) | босго (сканы талбай) | хоргүй/хортой хавдар |

Мөн `results/names.json` хэрэгтэй. `inference.py` эдгээрийг автоматаар татаж ашиглана, гараар татах шаардлагагүй.

### ❌ Апп-д хэрэггүй (зөвхөн харьцуулалт, тайланд)

| Файл | Юу вэ |
|---|---|
| `unet_ct_mc_baseline.pt`, `unet_mri_mc_baseline.pt`, `unet_us_mc_baseline.pt`, `unet_xray_mc_baseline.pt` | Зөвхөн зураг хардаг baseline (эрхтний маскгүй) |
| `unet_ct_guided.pt`, `unet_ct_baseline.pt` | CT хавдар бий/үгүй (нэг ангилал) туршилт |

### Ачаалах жишээ

```python
import json, torch, numpy as np, segmentation_models_pytorch as smp

NAMES = json.load(open('results/names.json'))

def model(name):
    m = smp.Unet('resnet34', encoder_weights=None, in_channels=2, classes=len(NAMES[name]) + 1)
    m.load_state_dict(torch.load(f'unet_{name}_mc_guided.pt', map_location='cpu'))
    return m.eval()

def predict(m, image_256, organ_mask_256):
    t = torch.tensor(np.stack([image_256 / 255, organ_mask_256])[None], dtype=torch.float32)
    with torch.no_grad():
        p = m(t).softmax(1)[0].numpy()
    return p.argmax(0), p
```

Оролт нь 256×256 саарал зураг (0–255) болон эрхтний маск (0/1). CT зургийг −200…300 HU цонхоор 0–255 болгоно.

## Өгөгдөл

Өгөгдөл энэ repo-д ороогүй. Бүгд нийтэд нээлттэй:

| Төрөл | Dataset | Хэмжээ |
|---|---|---|
| Рентген | ChestX-Det | 3,578 зураг, 13 өвчин |
| CT | FLARE PancancerCTSeg | 270 өвчтөн, 5,265 зүсэлт, 9 хавдар |
| MRI | MSD Task01 BrainTumour | 484 өвчтөн, 7,260 зүсэлт |
| Хэт авиан | Annotated Ultrasound Liver | 732 зураг |
| Хэт авианы эрхтэн | CAMUS, Fetal Abdominal Structures, RUS | 900 / 1,588 / 61 |

Kaggle: `narkabna/medical-data-xray-ct-mri`, `narkabna/medical-organ-masks`, `orvile/annotated-ultrasound-liver-images-dataset`.

## Тохиргоо

U-Net + ResNet34 (ImageNet pretrained, бүрэн fine-tuning) · 256×256 · 30 epoch · batch 16 · AdamW (lr 1e-3, weight decay 1e-4) · cosine scheduler · CE + Dice loss · өвчтөнөөр 80/20 хуваалт · seed 0.

## Мэдэгдэж буй сул тал

- CT-ийн элэгний хавдрын ангилал бүдүүн гэдэс гэж буруу холбогдсон. Эрхтнийг автоматаар сонгох дүрмийн алдаа: байршил зөв, нэр буруу.
- Рентгенд нэг пикселд нэг өвчин (multi-label биш).
- Validation set, data augmentation, early stopping байхгүй.
- Хэмжүүр зураг бүрээр тооцоологдсон, өвчтөнөөр биш.

## Ажиллуулах

```bash
pip install -r requirements.txt
```

Notebook-уудыг Kaggle (GPU T4) эсвэл Colab дээр дарааллаар нь ажиллуулна. Kaggle/Colab-ийн нууц түлхүүрийг Secrets-ээр өгнө, кодонд бичихгүй.
