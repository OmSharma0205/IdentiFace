# IdentiFace

Modern face recognition with deep learning and HOG algorithm.

## Features & Workflow

1. **Face Detection (HOG Algorithm)**  
   We are using the [Histogram of Oriented Gradients](http://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf) (HOG) method. Instead of computing gradients for every pixel of the image (way too much detail), we compute the weighted vote orientation gradients of 16x16 pixels squares. This generates a simple representation (HOG image) that captures the basic structure of a face.  
   For this technique, we use the `dlib` Python library to generate and view HOG representations of images.

   ```python
   face_detector = dlib.get_frontal_face_detector()
   detected_faces = face_detector(image, 1)
   ```
