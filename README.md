
# MedSegAssist

### AI-powered Medical Image Segmentation & Clinical Decision Support

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)

**AI Changemakers 100×100 Capstone · Team 8**

*See Clearly. Decide with Insight.*

---

## Overview | Төслийн тухай

**MedSegAssist** нь эмнэлгийн дүрс оношилгооны зургийг хиймэл оюун ашиглан боловсруулж, хүний биеийн эрхтэн болон эмгэг өөрчлөлт байж болзошгүй хэсгийг өнгөөр ялган харуулах, эмчийн шийдвэр гаргалтад дэмжлэг үзүүлэх систем юм.

Энэхүү төсөл нь дүрс оношилгооны мэргэжлийн эмчийн хүртээмж, ажлын ачаалал, шинжилгээний зураг боловсруулах хугацаатай холбоотой асуудлыг технологийн тусламжтайгаар бууруулахыг зорьж байна.

Систем нь дөрвөн төрлийн дүрс оношилгоог дэмжинэ.

| Modality | Шинжилгээ | Судалж буй эмгэг |
|---|---|---|
| X-ray | Рентген | 13 төрлийн эмгэг өөрчлөлт |
| CT | Компьютер томограф | 9 төрлийн хавдар |
| MRI | Соронзон резонанст томограф | Тархины хавдрын 3 дэд бүс |
| Ultrasound | Хэт авиан | Элэгний хоргүй болон хортой хавдар |

> MedSegAssist нь эмчийг орлох бус, эмчийн ажлыг дэмжих судалгааны прототип юм.

---

## Key Features | Үндсэн боломжууд

- Дөрвөн төрлийн эмнэлгийн дүрс боловсруулах
- Эрхтэн болон анатомийн бүсийг автоматаар ялгах
- Эмгэг өөрчлөлтийн байршил, хэлбэрийг тодорхойлох
- Илрүүлсэн хэсгийг өнгөөр ялган харуулах
- Эмгэгийн хамрах талбайг тооцоолох
- REST API ашиглан бусад системтэй холбогдох
- Сургасан загваруудыг автоматаар татаж ашиглах

---

## How It Works | Ажиллагааны зарчим

MedSegAssist нь эмнэлгийн зургийг хоёр үндсэн үе шаттайгаар боловсруулдаг.

### Stage 1 — Organ Segmentation

Эхлээд шинжилгээний зураг дээр эрхтэн эсвэл судлах анатомийн бүс хаана байрлаж байгааг тодорхойлно.

Энэ мэдээллийг эрхтний байршлыг илэрхийлсэн нэмэлт зураг буюу **Organ Mask** болгон хувиргана.

### Stage 2 — Pathology Segmentation

Шинжилгээний эх зураг болон эрхтний маскийг хамтад нь ашиглан эмгэг өөрчлөлт байж болзошгүй хэсгийг ялган тэмдэглэнэ.

Энэ үйл явцыг **Organ-guided Pathology Segmentation** гэж нэрлэнэ.

```mermaid
flowchart TD
    A["Medical Image"] --> B["Image Preprocessing"]
    B --> C["Organ Segmentation"]
    B --> D["Original Image"]
    C --> E["Organ Mask"]
    D --> F["Two-channel Input"]
    E --> F
    F --> G["U-Net + ResNet34"]
    G --> H["Pathology Segmentation"]
    H --> I["Visualized Results"]
    I --> J["Medical Professional Review"]
```

---

## Research Approach | Судалгааны арга

Судалгааны үндсэн зорилго нь эрхтний байршлын мэдээллийг хиймэл оюунд нэмэлтээр өгснөөр эмгэг өөрчлөлтийг илүү сайн ялган тэмдэглэх боломжтой эсэхийг тодорхойлох юм.

Үүний тулд хоёр аргыг харьцуулсан.

### Baseline Model

Зөвхөн шинжилгээний эх зургийг ашиглан эмгэгийг илрүүлнэ.

```mermaid
flowchart LR
    A["Medical Image"] --> B["U-Net"]
    B --> C["Pathology Mask"]
```

### Organ-guided Model

Шинжилгээний эх зураг болон эрхтний байршлын мэдээллийг хамтад нь ашиглана.

```mermaid
flowchart LR
    A["Medical Image"] --> C["Combined Input"]
    B["Organ Mask"] --> C
    C --> D["U-Net"]
    D --> E["Pathology Mask"]
```

| Configuration | Baseline | Organ-guided |
|---|---|---|
| Medical image | Yes | Yes |
| Organ mask | No | Yes |
| Input channels | 1 | 2 |
| Architecture | U-Net | U-Net |
| Encoder | ResNet34 | ResNet34 |
| Pretrained weights | ImageNet | ImageNet |
| Fine-tuning | Full | Full |

Хоёр аргыг ижил өгөгдлийн хуваалт болон үндсэн сургалтын тохиргоогоор сургаж харьцуулсан.

---

## Dataset | Өгөгдөл

Судалгаанд нийтэд нээлттэй эмнэлгийн дүрс оношилгооны өгөгдлийн сангуудыг ашигласан.

| Modality | Dataset | Images / Slices | Classes |
|---|---|---:|---:|
| X-ray | ChestX-Det | 3,578 | 13 |
| CT | FLARE PancancerCTSeg | 5,265 | 9 |
| MRI | MSD Task01 BrainTumour | 7,260 | 3 |
| Ultrasound | Annotated Ultrasound Liver | 732 | 2 |
| **Total** | | **16,835** | |

CT өгөгдөл нь 270 өвчтөн, MRI өгөгдөл нь 484 өвчтөний шинжилгээнээс бүрдэнэ.

### Additional Organ Segmentation Datasets

| Dataset | Samples |
|---|---:|
| CAMUS | 900 |
| Fetal Abdominal Structures | 1,588 |
| RUS | 61 |

### Data Sources

- [Medical Data — X-ray, CT, MRI](https://www.kaggle.com/datasets/narkabna/medical-data-xray-ct-mri)
- [Medical Organ Masks](https://www.kaggle.com/datasets/narkabna/medical-organ-masks)
- [Annotated Ultrasound Liver Images](https://www.kaggle.com/datasets/orvile/annotated-ultrasound-liver-images-dataset)

Өгөгдлийн файлуудыг энэхүү repository-д байршуулаагүй.

---

## Model Architecture | Загварын архитектур

Эмгэгийн сегментацид **U-Net + ResNet34** архитектурыг ашигласан.

```mermaid
flowchart LR
    A["Input 256x256"] --> B["Encoder"]
    B --> C["Bottleneck"]
    C --> D["Decoder"]
    D --> E["Segmentation Mask"]
    B -. "Skip Connections" .-> D
```

| Component | Description |
|---|---|
| Encoder | Зургийн чухал шинж чанаруудыг ялган авна. |
| Bottleneck | Ялган авсан өндөр түвшний мэдээллийг төлөөлнө. |
| Decoder | Эмгэгийн байршил, хэлбэрийг маск болгон гаргана. |
| Skip Connections | Зургийн нарийн мэдээллийг Decoder руу дамжуулна. |

ResNet34 encoder-ийн ImageNet өгөгдөл дээр урьдчилан сургасан жинг ашиглаж, эмнэлгийн дүрс оношилгооны өгөгдөл дээр загварын бүх давхаргыг үргэлжлүүлэн сургасан.

### Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Architecture | U-Net |
| Encoder | ResNet34 |
| Encoder weights | ImageNet |
| Image size | 256 × 256 |
| Epochs | 30 |
| Batch size | 16 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Scheduler | Cosine Annealing |
| Multiclass loss | Cross-Entropy + Dice Loss |
| Train/Test split | 80/20 |
| Split strategy | Patient-level grouping |
| Random seed | 0 |
| GPU | NVIDIA T4 |

Нийт найман үндсэн олон ангиллын загвар сургасан. CT зураг дээр нэмэлт хоёртын сегментацийн туршилт хийсэн.

---

## Evaluation Metrics | Үнэлгээний хэмжүүр

| Metric | Description |
|---|---|
| Dice Score | AI-ийн тэмдэглэсэн хэсэг зөв тэмдэглэгээтэй хэр сайн давхцаж байгааг хэмжинэ. |
| IoU | Давхцсан талбайг нийт хамарсан талбайтай харьцуулна. |
| Sensitivity | Эмгэгтэй зургуудын хэдийг зөв илрүүлснийг хэмжинэ. |
| Specificity | Эмгэггүй зургуудын хэдийг зөв таньсныг хэмжинэ. |

---

## Experimental Results | Туршилтын үр дүн

### Multiclass Mean Dice

| Modality | Baseline | Organ-guided | Difference |
|---|---:|---:|---:|
| CT | 0.282 | **0.376** | +0.094 |
| MRI | 0.580 | **0.583** | +0.003 |
| Ultrasound | **0.431** | 0.400 | -0.031 |
| X-ray | **0.196** | 0.166 | -0.030 |

![Dice Comparison](results/charts/01_dice_compare.png)

CT зураг дээр эрхтний байршлын мэдээлэл ашигласнаар олон ангиллын дундаж Dice үзүүлэлт **33.3%-иар харьцангуй сайжирсан**.

MRI дээр үр дүн ойролцоо байсан бол рентген болон хэт авиан дээр үзүүлэлт буурсан.

### CT Binary Segmentation

| Metric | Baseline | Organ-guided | Improvement |
|---|---:|---:|---:|
| Dice | 0.450 | **0.543** | +20.7% |
| IoU | 0.290 | **0.372** | +28.3% |

Энэ туршилтад хавдрын төрлийг ялгахгүйгээр хавдрын бүсийг нэг ангилал болгон тэмдэглэсэн.

### Foreground Segmentation & Detection

| Modality | Model | Dice | Sensitivity | Specificity |
|---|---|---:|---:|---:|
| CT | Baseline | 0.512 | 0.543 | **0.805** |
| CT | Organ-guided | **0.565** | **0.631** | 0.782 |
| Ultrasound | Baseline | **0.696** | 0.812 | 0.833 |
| Ultrasound | Organ-guided | 0.695 | 0.812 | **1.000*** |
| MRI | Baseline | **0.873** | **0.901** | 0.958 |
| MRI | Organ-guided | 0.870 | 0.878 | **0.979** |
| X-ray | Baseline | **0.661** | **0.885** | 0.687 |
| X-ray | Organ-guided | 0.640 | 0.825 | **0.718** |

\* Хэт авианы Specificity нь ердөө 18 эмгэггүй зураг дээр тооцоологдсон.

Энэхүү хүснэгтийн Dice нь бүх эмгэгийг нэгтгэсэн хэмжүүр бөгөөд Multiclass Mean Dice-аас ялгаатай.

![Specificity Comparison](results/charts/02_specificity_compare.png)

### CT Per-class Performance

![CT Per Cancer](results/charts/03_ct_per_cancer.png)

### Training Loss

![Training Loss](results/charts/04_loss_curves.png)

### Key Findings

- CT дээр Organ-guided арга хамгийн их сайжрал үзүүлсэн.
- MRI дээр хоёр аргын үр дүн ойролцоо байна.
- Рентген болон хэт авианы сегментацийг сайжруулах шаардлагатай.
- MRI, рентген, хэт авиан дээр Specificity нэмэгдсэн.
- CT дээр Sensitivity нэмэгдсэн боловч Specificity буурсан.

Эдгээр нь судалгааны тест өгөгдлийн үр дүн бөгөөд эмнэлзүйн баталгаажуулалт биш юм.

---

## Technology Stack

| Category | Technology |
|---|---|
| Language | Python |
| Deep Learning | PyTorch |
| Computer Vision | OpenCV |
| Segmentation | Segmentation Models PyTorch |
| Architecture | U-Net, ResNet34 |
| Organ Segmentation | TotalSegmentator, HybridGNet, PSPNet |
| Data Processing | NumPy, NiBabel |
| Backend | FastAPI |
| API Server | Uvicorn |
| Training | Google Colab, Kaggle |
| Version Control | Git, GitHub |

---

## Repository Structure

```text
medsegassist-ml/
├── notebooks/
│   ├── 01_Data_Prep_Xray_CT_MRI.ipynb
│   ├── 02_Organ_Segmentation.ipynb
│   ├── 03_Ultrasound_Organ_Segmentation.ipynb
│   ├── 05_Pathology_Training.ipynb
│   ├── 06_Test.ipynb
│   └── 09_Test_Own_Image.ipynb
│
├── results/
│   ├── results_ct.csv
│   ├── results_mc.csv
│   ├── test_summary.csv
│   ├── names.json
│   ├── charts/
│   ├── demo/
│   └── history/
│
├── inference.py
├── app.py
├── demo.ipynb
├── requirements.txt
└── README.md
```

### Notebook Workflow

| Notebook | Description |
|---|---|
| 01 | Өгөгдөл цуглуулах, боловсруулах |
| 02 | Эрхтний маск үүсгэх |
| 03 | Хэт авианы эрхтэн ялгах загвар сургах |
| 05 | Baseline болон Organ-guided загвар сургах |
| 06 | Загварын үр дүнг үнэлэх |
| 09 | Шинэ зураг оруулж турших |

05, 06, 09 notebook-ийн Kaggle сургалт, туршилтын output хадгалагдсан.

03 notebook-ийн зурган output-ыг файлын хэмжээг багасгах зорилгоор хассан.

---

## Model Weights

Сургасан загваруудыг [GitHub Releases](../../releases) хэсэгт байршуулсан.

### Application Models

| Modality | Pathology Model | Inference Mask |
|---|---|---|
| CT | [Download](https://github.com/medsegassist/medsegassist-ml/releases/download/v1.0-models/unet_ct_mc_guided.pt) | TotalSegmentator |
| X-ray | [Download](https://github.com/medsegassist/medsegassist-ml/releases/download/v1.0-models/unet_xray_mc_guided.pt) | PSPNet |
| MRI | [Download](https://github.com/medsegassist/medsegassist-ml/releases/download/v1.0-models/unet_mri_mc_guided.pt) | Brain threshold |
| Ultrasound | [Download](https://github.com/medsegassist/medsegassist-ml/releases/download/v1.0-models/unet_us_mc_guided.pt) | Scan-area threshold |

Загвар тус бүр ойролцоогоор 98 MB хэмжээтэй.

Одоогийн аппликейшний прототип нь дөрвөн Organ-guided загварыг ашиглахаар тохируулагдсан.

`inference.py` нь шаардлагатай загваруудыг автоматаар татаж ашиглана.

### Research Models

```text
unet_ct_mc_baseline.pt
unet_mri_mc_baseline.pt
unet_xray_mc_baseline.pt
unet_us_mc_baseline.pt
unet_ct_guided.pt
unet_ct_baseline.pt
```

Эдгээр загваруудыг судалгааны харьцуулалтад ашигласан.

---

## Getting Started

### 1. Clone Repository

```bash
git clone https://github.com/medsegassist/medsegassist-ml.git
cd medsegassist-ml
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Python Inference

```python
from inference import analyze, load_all

load_all()

result = analyze(
    "image.png",
    "xray",
    out="result.png"
)

print(result)
```

### CT Analysis

```python
result = analyze(
    "ct.nii.gz",
    "ct",
    organ="элэг",
    out="result.png"
)
```

### Supported Modalities

| Value | Modality |
|---|---|
| xray | X-ray |
| ct | Computed Tomography |
| mri | Magnetic Resonance Imaging |
| us | Ultrasound |

Хэрэглэгч шинжилгээний төрлийг сонгоно. Систем зургийн төрлийг автоматаар танихгүй.

CT шинжилгээнд `.nii` болон `.nii.gz` формат ашиглана.

### Example Output

```json
[
    {
        "mn": "Хаван",
        "score": 0.95,
        "where": "Тархи, дунд хэсэг",
        "organ_pct": 3.2
    }
]
```

| Field | Description |
|---|---|
| mn | Таамагласан эмгэгийн нэр |
| score | Загварын таамаглалын оноо |
| where | Байршлын тайлбар |
| organ_pct | Маскт тулгуурласан хамрах талбайн хувь |

`score` нь өвчтэй байх эмнэлзүйн магадлал биш.

`organ_pct` нь эрхтний нийт эзлэхүүний хэмжилт биш.

---

## REST API

### Start Server

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

### Swagger Documentation

http://localhost:8000/docs

### Endpoint

```http
POST /predict
```

Content-Type: `multipart/form-data`

| Parameter | Type | Description |
|---|---|---|
| file | File | Шинжилгээний зураг |
| kind | String | xray, ct, mri, us |
| organ | String | CT-д судлах эрхтэн |

### Request Example

```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@image.png" \
  -F "kind=xray"
```

### Response Format

```json
{
    "findings": [],
    "image": "<base64-encoded PNG>"
}
```

API нь илрүүлэлтийн мэдээлэл болон боловсруулсан зургийг буцаана.

Буруу эсвэл унших боломжгүй зураг оруулбал HTTP 400 болон Монгол хэл дээрх алдааны мэдээлэл буцаана.

---

## Demo

Google Colab дээр өөрийн зураг ашиглан турших:

- [Demo Notebook](demo.ipynb)
- [Custom Image Testing](notebooks/09_Test_Own_Image.ipynb)
- [Example Results](results/demo/)
- [Evaluation Charts](results/charts/)

---

## Known Limitations

- CT-ийн элэг болон бүдүүн гэдэсний ангилал, эрхтэн сонгох дүрэмд алдаа илэрсэн.
- CT-ийн эрхтэн сонгох дүрэмд өгөгдөл алдагдах эрсдэл байгаа эсэхийг шалгах шаардлагатай.
- Рентгенд нэг пиксел дээр олон эмгэгийг зэрэг тэмдэглэх боломжгүй.
- Сургалт болон inference үеийн эрхтний маск үүсгэх арга зарим төрөлд ялгаатай.
- Тусдаа validation set, data augmentation, early stopping ашиглаагүй.
- Үр дүнг нэг өгөгдлийн хуваалтаар үнэлсэн.
- Хэмжүүрүүдийг өвчтөнөөр бус, зураг болон зүсэлтээр тооцоолсон.
- Эмнэлзүйн хараат бус баталгаажуулалт хийгдээгүй.

---

## Roadmap

- [x] Medical dataset preparation
- [x] Organ segmentation
- [x] Baseline model training
- [x] Organ-guided model training
- [x] Model evaluation
- [x] Python inference module
- [x] REST API prototype
- [ ] Training-inference consistency
- [ ] Model optimization
- [ ] External validation
- [ ] Web application
- [ ] Generative AI integration
- [ ] Clinical validation

---

## Ethics & Safety

MedSegAssist төслийн үндсэн зарчим:

- Өвчтөний мэдээллийн нууцлалыг хамгаалах.
- Өгөгдөл болон загварын лицензийг мөрдөх.
- Загварын алдаа, хязгаарлалтыг ил тод мэдээлэх.
- Эмчийн хяналт, шийдвэрийг орлохгүй байх.
- Бодит хэрэглээнд нэвтрүүлэхээс өмнө эмнэлзүйн баталгаажуулалт хийх.

---

## Team

**AI Changemakers 100×100 Capstone**

**Team 8 — Healthcare AI**

Бид хиймэл оюун, өгөгдлийн шинжлэх ухаан, программ хангамж болон анагаах ухааны мэдлэгийг нэгтгэн эрүүл мэндийн салбарын бодит асуудлыг шийдвэрлэх зорилготой.

## Contact

- Email: medsegassist@gmail.com
- GitHub: [MedSegAssist](https://github.com/medsegassist)

---

## Disclaimer

MedSegAssist is a research prototype designed to support medical image analysis. It is not a certified medical device and must not be used as a substitute for professional medical diagnosis, treatment, or clinical judgment.

---

**MedSegAssist**

*Artificial Intelligence for Better Healthcare Accessibility.*
