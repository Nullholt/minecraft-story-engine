import cv2,sys,numpy as np
import os
S=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'tmp')+'/'; os.makedirs(S,exist_ok=True); v=cv2.VideoCapture(sys.argv[1]); im=[]
for t in sys.argv[3:]:
    v.set(cv2.CAP_PROP_POS_FRAMES,int(round(float(t)*v.get(5)))); ok,f=v.read(); im.append(f)
cv2.imwrite(S+sys.argv[2],np.concatenate(im,1),[cv2.IMWRITE_JPEG_QUALITY,93])
