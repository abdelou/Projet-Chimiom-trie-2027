"""Chimiometrie 2027 — combined project (SVM + six RGB descriptors).
Local: pip install numpy pandas scipy scikit-learn openpyxl matplotlib seaborn opencv-python-headless joblib
        python chimiometrie_2027_final.py --dataset Data_Challenge_CHIMIOMETRIE_2027.zip --quick
Remove --quick for the full protocol. No external training data or pretrained weights.
"""
# %% [1] Imports and reference configuration
import argparse
import io
import json
from pathlib import Path
from collections import defaultdict
from itertools import product
import zipfile
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from openpyxl import load_workbook
import joblib

SEED = 42
MORPHO = ['volume [mm^3]', 'length [mm]', 'width [mm]']
COLOR = ['L', 'A', 'B']
RGB_NAMES = ['Circularity', 'Solidity', 'Lightness_std', 'Contrast', 'Homogeneity', 'Energy']
CLASSES = ['Altarus', 'Atoll', 'Avatar', 'Greenway', 'Kameleon', 'Orchestra', 'Tiberius']
# Exact December reference: eval_common_protocol.py (weights ordered NIR, color, morphology).
REFERENCE = (11, (3., 1., .5), 50., .05)
RGB_WEIGHTS = [0., .01, .05, .1, .25, .5, 1., 2.]
BASE_GRID = list(product([11, 15], [(1., 1., 0.), (2., 1., .5), (3., 1., .5)], [25., 50., 100.], [.02, .05]))
GROUPS = {'Reference without RGB': [], 'Shape': [0, 1], 'Lightness': [2], 'Texture': [3, 4, 5], 'All RGB': list(range(6))}

# %% [2] Dataset: preserve row alignment and original spectral column order
class Dataset:
    def __init__(self, path):
        self.path = Path(path)
        self.z = zipfile.ZipFile(self.path) if self.path.is_file() else None
        self.names = self.z.namelist() if self.z else [str(p.relative_to(self.path)) for p in self.path.rglob('*') if p.is_file()]
        self.names = [n for n in self.names if not n.endswith('/') and '__MACOSX' not in n]
        self.images = defaultdict(list)
        for n in self.names:
            if Path(n).suffix.lower() in {'.png', '.jpg', '.jpeg'}:
                self.images[Path(n).stem.casefold()].append(n)

    def read(self, name):
        return self.z.read(name) if self.z else (self.path / name).read_bytes()

    def find(self, filename):
        matches = [n for n in self.names if Path(n).name == filename]
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one {filename}, got {matches}')
        return matches[0]

    def image(self, name):
        key = Path(str(name)).stem.casefold()
        matches = self.images.get(key, [])
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one image for {name}, got {matches}')
        import cv2
        image = cv2.imdecode(np.frombuffer(self.read(matches[0]), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Unreadable image: {name}')
        return image

    def close(self):
        if self.z:
            self.z.close()


def load_data(dataset):
    cal = pd.read_excel(io.BytesIO(dataset.read(dataset.find('Calibration_set_challenge.xlsx'))))
    pred = pd.read_excel(io.BytesIO(dataset.read(dataset.find('Prediction_set_challenge.xlsx'))))
    def wavelength(c):
        try:
            return np.isfinite(float(c))
        except (ValueError, TypeError):
            return False
    nir = [c for c in cal.columns if wavelength(c)]
    assert len(nir) == 512, 'Expected 512 wavelengths'
    assert np.all(np.diff(np.array(nir, dtype=float)) > 0), 'Unexpected wavelength order'
    cols = nir + COLOR + MORPHO
    assert len(cal) == 1750 and len(pred) == 700
    assert cal['Variety'].notna().all()
    y = cal['Variety'].astype(str).to_numpy()
    assert pd.Series(y).value_counts().to_dict() == dict.fromkeys(CLASSES, 250)
    assert pred['ID'].astype(str).str.strip().is_unique
    assert set(pred['ID'].astype(str).str.strip()) == {f'VAL_{i:03d}' for i in range(1,701)}
    def matrix(df):
        X = df[cols].to_numpy(dtype=float)
        X[~np.isfinite(X)] = np.nan
        m = X[:, 515:518]
        m[m <= 0] = np.nan
        return X
    X, T = matrix(cal), matrix(pred)
    print(f'Calibration {X.shape}; prediction {T.shape}; invalid morphology: {np.isnan(X[:,515:518]).sum()} values')
    return cal, pred, X, T, y

# %% [3] Fold-safe weighted block scaling + reference SVM
class Multiblock(BaseEstimator, TransformerMixin):
    def __init__(self, window=11, weights=(3.,1.,.5), image_weight=0.):
        self.window = window
        self.weights = weights
        self.image_weight = image_weight

    def _blocks(self, X):
        X = np.asarray(X, dtype=float)
        blocks = [X[:,:512], X[:,512:515], X[:,515:518]]
        weights = list(self.weights)
        if X.shape[1] > 518:
            blocks.append(X[:,518:]); weights.append(self.image_weight)
        return zip(blocks, weights)

    def _nir(self, X):
        sd = X.std(axis=1, keepdims=True, ddof=0)
        sd[sd == 0] = 1.
        X = (X-X.mean(axis=1,keepdims=True))/sd
        return savgol_filter(X, self.window, 2, deriv=2, axis=1)

    def fit(self, X, y=None):
        self.transforms_ = []
        self.n_features_in_ = X.shape[1]
        for k, (block, weight) in enumerate(self._blocks(X)):
            if weight == 0:
                self.transforms_.append(None); continue
            imp = SimpleImputer(strategy='median', keep_empty_features=True)
            b = imp.fit_transform(block)
            if k == 0: b = self._nir(b)
            scaler = StandardScaler().fit(b)
            scaled = scaler.transform(b)
            norm = np.linalg.norm(scaled, 'fro') / np.sqrt(len(b))
            self.transforms_.append((imp, scaler, np.sqrt(weight)/(norm if norm > 0 else 1.)))
        return self

    def transform(self, X):
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Feature count differs from training')
        out = []
        for k, ((block, _), fitted) in enumerate(zip(self._blocks(X), self.transforms_)):
            if fitted is None: continue
            imp, scaler, factor = fitted
            b = imp.transform(block)
            if k == 0: b = self._nir(b)
            out.append(scaler.transform(b) * factor)
        return np.hstack(out)


def model(config=REFERENCE, rgb_weight=0.):
    window, weights, C, gamma = config
    return Pipeline([('preprocess', Multiblock(window, weights, rgb_weight)),
                     ('classifier', SVC(kernel='rbf', C=C, gamma=gamma, random_state=SEED))])

# %% [4] Six RGB features — classical computer vision, no pretrained network
def segment_seed(image):
    import cv2
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([mask[0,:], mask[-1,:], mask[:,0], mask[:,-1]])
    if border.mean() > 127: mask = cv2.bitwise_not(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: raise ValueError('No seed contour')
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) <= 0: raise ValueError('Degenerate seed contour')
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
    return gray, mask > 0, contour


def describe_image(image):
    import cv2
    gray, mask, contour = segment_seed(image)
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    hull = cv2.contourArea(cv2.convexHull(contour))
    L = cv2.cvtColor(image.astype(np.float32)/255, cv2.COLOR_BGR2LAB)[:,:,0]
    q = gray.astype(np.int32)//8
    h,w = q.shape
    i,j = np.indices((32,32)); delta2 = (i-j)**2
    texture = []
    for dy,dx in [(0,1),(1,0),(1,1),(1,-1)]:
        y0,y1 = max(0,-dy),min(h,h-dy)
        x0,x1 = max(0,-dx),min(w,w-dx)
        a=q[y0:y1,x0:x1]; b=q[y0+dy:y1+dy,x0+dx:x1+dx]
        valid=mask[y0:y1,x0:x1] & mask[y0+dy:y1+dy,x0+dx:x1+dx]
        if not valid.any(): continue
        G=np.bincount(32*a[valid]+b[valid],minlength=1024).reshape(32,32).astype(float)
        G+=G.T.copy(); G/=G.sum()
        texture.append([(G*delta2).sum(), (G/(1+delta2)).sum(), np.sqrt((G**2).sum())])
    tex = np.mean(texture,axis=0) if texture else [np.nan]*3
    return np.array([4*np.pi*area/(perimeter**2+1e-8), area/(hull+1e-8), L[mask].std(), *tex])


def extract_images(dataset, names, tag):
    values, failures = [], []
    for k,name in enumerate(names,1):
        image = dataset.image(name)
        try: values.append(describe_image(image))
        except ValueError as exc:
            values.append(np.full(6,np.nan)); failures.append((str(name), str(exc)))
        if k%250==0 or k==len(names): print(f'{tag}: {k}/{len(names)} images', flush=True)
    if failures: print(f'{tag} failed segmentations (imputed within folds): {failures}')
    return np.vstack(values), failures

# %% [5] Repeated CV and fixed-weight image ablation
def repeated_splits(X,y,repeats):
    return [split for rep in range(repeats) for split in StratifiedKFold(5,shuffle=True,random_state=100+rep).split(X,y)]


def evaluate_repeated(X,y,splits,jobs,weight=0.):
    s = cross_val_score(model(rgb_weight=weight),X,y,cv=splits,scoring='accuracy',n_jobs=jobs,error_score='raise')
    return 100*s.reshape(-1,5).mean(axis=1)


def sample_sd(v):
    return float(np.std(v,ddof=1)) if len(v)>1 else float('nan')


def ablation(X,R,y,repeats,jobs,out):
    splits = repeated_splits(X,y,repeats)
    rows=[]; base=None; all_reps=[]
    for name,ids in GROUPS.items():
        data = np.column_stack([X,R[:,ids]]) if ids else X
        weight = .1 if ids else 0.
        vals=evaluate_repeated(data,y,splits,jobs,weight)
        if base is None: base=vals.copy()
        row={'Model':name,'Features':data.shape[1], 'RGB_weight':weight,'Accuracy_pct':vals.mean(),'SD_pct':sample_sd(vals),'Delta_pp':(vals-base).mean()}
        rows.append(row); print(row,flush=True)
        all_reps.extend({'Model':name,'Repetition':i+1,'Accuracy_pct':v} for i,v in enumerate(vals))
    result=pd.DataFrame(rows)
    result.to_csv(out/'RGB_ablation.csv',index=False)
    pd.DataFrame(all_reps).to_csv(out/'repeated_cv_scores.csv',index=False)
    return result

# %% [6] Nested CV: reproduce December grid, then optimize RGB on inner folds
def config_dict(config,weight):
    w,weights,C,gamma=config
    return dict(window=w,nir_weight=weights[0],color_weight=weights[1],morphology_weight=weights[2],C=C,gamma=gamma,RGB_weight=weight)


def tune(X,R,y,inner_splits,jobs,quick=False):
    configs=[REFERENCE, (11,(3.,1.,.5),100.,.05)] if quick else BASE_GRID
    best_cfg=None; best_score=-np.inf
    for config in configs:
        score=cross_val_score(model(config),X,y,cv=inner_splits,n_jobs=jobs,error_score='raise').mean()
        if score>best_score: best_cfg,best_score=config,score
    full=np.column_stack([X,R]); weights=[0.,.1,.5] if quick else RGB_WEIGHTS
    weight_scores={0.:best_score}; best_weight=0.; best_rgb_score=best_score
    for weight in weights[1:]:
        score=cross_val_score(model(best_cfg,weight),full,y,cv=inner_splits,n_jobs=jobs,error_score='raise').mean()
        weight_scores[weight]=score
        if score>best_rgb_score: best_weight,best_rgb_score=weight,score
    return best_cfg,best_weight,weight_scores


def nested(X,R,y,jobs,out,quick=False):
    full=np.column_stack([X,R]); p0=np.empty_like(y); p1=np.empty_like(y)
    rows=[]; weights_rows=[]
    for fold,(tr,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(X,y),1):
        inner=list(StratifiedKFold(3,shuffle=True,random_state=42+fold).split(X[tr],y[tr]))
        cfg,w,scores=tune(X[tr],R[tr],y[tr],inner,jobs,quick)
        p0[va]=model(cfg).fit(X[tr],y[tr]).predict(X[va])
        p1[va]=model(cfg,w).fit(full[tr],y[tr]).predict(full[va])
        a,b=100*accuracy_score(y[va],p0[va]),100*accuracy_score(y[va],p1[va])
        rows.append({'Fold':fold,**config_dict(cfg,w),'Base_accuracy_pct':a,'RGB_accuracy_pct':b,'Delta_pp':b-a,
                     'Base_macro_F1':f1_score(y[va],p0[va],average='macro'),'RGB_macro_F1':f1_score(y[va],p1[va],average='macro')})
        weights_rows.extend({'Fold':fold,'RGB_weight':weight,'Inner_accuracy_pct':100*score} for weight,score in scores.items())
        print(f'Outer fold {fold}: base {a:.2f}%, RGB optional {b:.2f}%, {config_dict(cfg,w)}',flush=True)
    folds=pd.DataFrame(rows); folds.to_csv(out/'nested_folds.csv',index=False)
    pd.DataFrame(weights_rows).to_csv(out/'RGB_weight_inner_scores.csv',index=False)
    summary=pd.DataFrame([{'Model':name,'Accuracy_pct':folds[col].mean(),'SD_fold_pct':folds[col].std(ddof=0),
                           'Pooled_OOF_macro_F1':f1_score(y,p,average='macro')} for name,col,p in [('Without RGB','Base_accuracy_pct',p0),('Optional RGB','RGB_accuracy_pct',p1)]])
    summary.to_csv(out/'nested_summary.csv',index=False)
    pd.DataFrame({'True':y,'Without_RGB':p0,'Optional_RGB':p1}).to_csv(out/'out_of_fold_predictions.csv',index=False)
    for name,p in [('without_RGB',p0),('optional_RGB',p1)]:
        pd.DataFrame(classification_report(y,p,output_dict=True,zero_division=0)).T.to_csv(out/f'class_report_{name}.csv')
    print(summary.to_string(index=False),flush=True)
    return summary,p0,p1

# %% [7] Figures, with observed results only
def figures(dataset,cal,R,y,abl,summary,p0,p1,out):
    import cv2
    fig,axes=plt.subplots(2,5,figsize=(14,6))
    for k,(_,row) in enumerate(cal.sample(5,random_state=42).iterrows()):
        image=dataset.image(row['ImageName']); axes[0,k].imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)); axes[0,k].set_title(row['Variety'])
        try: axes[1,k].imshow(segment_seed(image)[1],cmap='gray')
        except ValueError: axes[1,k].set_title('Failed segmentation')
        axes[0,k].axis('off'); axes[1,k].axis('off')
    fig.tight_layout(); fig.savefig(out/'segmentation.png',dpi=180); plt.close(fig)
    frame=pd.DataFrame(R,columns=RGB_NAMES); frame['Variety']=y
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for ax,feature in zip(axes.flat,RGB_NAMES):
        sns.boxplot(data=frame,x='Variety',y=feature,order=CLASSES,ax=ax); ax.tick_params(axis='x',rotation=45); ax.set_xlabel('')
    fig.tight_layout(); fig.savefig(out/'RGB_descriptors.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4)); vals=abl.Accuracy_pct.to_numpy(); errs=abl.SD_pct.fillna(0).to_numpy()
    bars=ax.barh(abl.Model,vals,xerr=errs,capsize=3); ax.bar_label(bars,fmt='%.2f%%',padding=3); ax.set_xlim(0,105); ax.set_xlabel('Accuracy (%)'); ax.set_title('Repeated CV — fixed RGB weight 0.1'); fig.tight_layout(); fig.savefig(out/'RGB_ablation.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14,6))
    for ax,p,title in zip(axes,[p0,p1],['Without RGB','Optional RGB']):
        sns.heatmap(confusion_matrix(y,p,labels=CLASSES),annot=True,fmt='d',cmap='Blues',xticklabels=CLASSES,yticklabels=CLASSES,ax=ax,cbar=False); ax.set_title(title); ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.tick_params(axis='x',rotation=45)
    fig.tight_layout(); fig.savefig(out/'nested_confusion.png',dpi=180); plt.close(fig)
    ws=pd.read_csv(out/'RGB_weight_inner_scores.csv'); fig,ax=plt.subplots(figsize=(8,4))
    for fold,part in ws.groupby('Fold'): ax.plot(part.RGB_weight,part.Inner_accuracy_pct,marker='o',alpha=.6,label=f'Fold {fold}')
    ax.set_xlabel('RGB block weight'); ax.set_ylabel('Inner CV accuracy (%)'); ax.set_title('RGB weight sensitivity (inner validation only)'); ax.legend(); fig.tight_layout(); fig.savefig(out/'RGB_weight_sensitivity.png',dpi=180); plt.close(fig)

# %% [8] Final training and checked Excel template
def final_prediction(dataset,X,R,T,U,y,pred,jobs,out,quick=False):
    inner=list(StratifiedKFold(3,shuffle=True,random_state=42).split(X,y))
    cfg,w,_=tune(X,R,y,inner,jobs,quick)
    est=model(cfg,w).fit(np.column_stack([X,R]),y)
    predictions=est.predict(np.column_stack([T,U]))
    ids=pred['ID'].astype(str).str.strip(); mapping=dict(zip(ids,predictions))
    assert len(mapping)==700 and set(predictions).issubset(CLASSES)
    wb=load_workbook(io.BytesIO(dataset.read(dataset.find('My_contribution.xlsx')))); ws=wb.active
    headers={str(c.value).strip():c.column for c in ws[1] if c.value is not None}; seen=[]
    for row in range(2,ws.max_row+1):
        value=ws.cell(row,headers['ID']).value
        if value is None: continue
        key=str(value).strip(); seen.append(key); ws.cell(row,headers['Variety'],str(mapping[key]))
    assert len(seen)==700 and len(set(seen))==700 and set(seen)==set(mapping)
    name='My_contribution_QUICK_NOT_FINAL.xlsx' if quick else 'My_contribution_combined.xlsx'
    wb.save(out/name)
    pd.DataFrame({'ID':ids,'Variety':predictions}).to_csv(out/'predictions.csv',index=False)
    joblib.dump(est,out/'combined_model.joblib')
    (out/'final_parameters.json').write_text(json.dumps(config_dict(cfg,w),indent=2))
    print('Final parameters:',config_dict(cfg,w)); print(pd.Series(predictions).value_counts()); print('Saved:',out/name)
    return out/name

# %% [9] Orchestration — full run or quick smoke test
def run(dataset_path,output='chimiometrie_results',quick=False,jobs=2):
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    dataset=Dataset(dataset_path)
    try:
        cal,pred,X,T,y=load_data(dataset)
        R,fail_cal=extract_images(dataset,cal['ImageName'].tolist(),'Calibration')
        U,fail_pred=extract_images(dataset,pred['ImageName' if 'ImageName' in pred else 'ID'].tolist(),'Prediction')
        assert R.shape==(1750,6) and U.shape==(700,6)
        pd.DataFrame(fail_cal+fail_pred,columns=['Image','Error']).to_csv(out/'segmentation_failures.csv',index=False)
        features=pd.DataFrame(R,columns=RGB_NAMES); features.insert(0,'ImageName',cal['ImageName']); features['Variety']=y; features.to_csv(out/'calibration_RGB_features.csv',index=False)
        ab=ablation(X,R,y,1 if quick else 20,jobs,out)
        summary,p0,p1=nested(X,R,y,jobs,out,quick)
        figures(dataset,cal,R,y,ab,summary,p0,p1,out)
        path=final_prediction(dataset,X,R,T,U,y,pred,jobs,out,quick)
        (out/'run_info.json').write_text(json.dumps({'quick':quick,'repetitions':1 if quick else 20,'outer_folds':5,'inner_folds':3,'note':'RGB selection is conditional on the best base configuration; not a joint grid. CV estimates same-batch interpolation, not new-batch generalization.'},indent=2))
        return path
    finally: dataset.close()

# %% [10] Local command-line entry point
if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',required=True,help='Official ZIP or extracted folder')
    parser.add_argument('--output',default='chimiometrie_results')
    parser.add_argument('--quick',action='store_true',help='Reduced grid and 1 repetition for testing only')
    parser.add_argument('--jobs',type=int,default=2)
    args=parser.parse_args()
    run(args.dataset,args.output,args.quick,args.jobs)

