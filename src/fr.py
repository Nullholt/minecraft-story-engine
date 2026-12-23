import sys; from render import *
import os
S_=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'tmp')+'/'; os.makedirs(S_,exist_ok=True)
out=sys.argv[1]; ts=[float(x) for x in sys.argv[2:]]
im=[render(t,720,1280,2) for t in ts]
cv2.imwrite(S_+out,np.concatenate(im,1)[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,93])
