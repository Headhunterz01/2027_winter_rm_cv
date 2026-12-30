import cv2 as cv
import numpy as np
from pathlib import Path
import sys,time
cv.setNumThreads(2)
root=Path(sys.argv[1])
pattern=(8,8)
square_mm=35.0
grid=np.zeros((64,3),np.float32)
grid[:,:2]=np.mgrid[:8,:8].T.reshape(-1,2)*square_mm
seen=set()
points=[]
names=[]
while True:
    finished=(root/'last.png').exists()
    for path in sorted(root.glob('[0-9]*.png')):
        if path in seen or time.time()-path.stat().st_mtime<.2:continue
        im=cv.imread(str(path),0)
        if im is None:continue
        if im.shape!=(1080,1440):raise ValueError(path)
        ok,p=cv.findChessboardCornersSB(im,pattern,flags=cv.CALIB_CB_ACCURACY|cv.CALIB_CB_EXHAUSTIVE)
        seen.add(path)
        if ok:
            points.append(p)
            names.append(path.name)
        print(path.name,ok,len(points),flush=True)
        (root/'progress.txt').write_text(f'accepted {len(points)} / {len(seen)}\n'+ '\n'.join(names))
    if finished and len(seen)==len(list(root.glob('[0-9]*.png'))):break
    time.sleep(.4)
if len(points)<10:sys.exit('Insufficient detected boards for automatic fit')
rms,k,d,rs,ts=cv.calibrateCamera([grid]*len(points),points,(1440,1080),None,None)
if not np.isfinite(rms) or not np.isfinite(k).all():raise ValueError('fit failed')
f=cv.FileStorage(str(root/'candidate.yaml'),cv.FILE_STORAGE_WRITE)
for key,value in dict(image_width=1440,image_height=1080,camera_matrix=k,dist_coeffs=d,rms=rms,board="Q9-400-35",inner_cols=8,inner_rows=8,square_mm_assumed=square_mm,views=len(points)).items():f.write(key,value)
f.release()
with (root/'errors.csv').open('w') as out:
    print('image,rms_px',file=out)
    for name,p,r,t in zip(names,points,rs,ts):
        print(name,cv.norm(cv.projectPoints(grid,r,t,k,d)[0],p)/np.sqrt(len(grid)),sep=',',file=out)
print(rms,k,d)
