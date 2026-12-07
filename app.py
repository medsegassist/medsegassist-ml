import os, base64, tempfile
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from inference import analyze, load_all

app = FastAPI(title='MedSegAssist')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])
load_all()


@app.post('/predict')
def predict(file: UploadFile = File(...), kind: str = Form(...), organ: str = Form('элэг')):
    name = (file.filename or '').lower()
    ext = '.nii.gz' if name.endswith('.nii.gz') else os.path.splitext(name)[1]
    d = tempfile.mkdtemp()
    path, out = os.path.join(d, 'input' + ext), os.path.join(d, 'result.png')
    with open(path, 'wb') as f:
        f.write(file.file.read())
    try:
        findings = analyze(path, kind, organ, out)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {'findings': findings, 'image': base64.b64encode(open(out, 'rb').read()).decode()}
