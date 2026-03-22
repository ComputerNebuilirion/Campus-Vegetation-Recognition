# **COMP 4423 Computer Vision Assignment 2**
# **Campus Vegetation Recognition**
### **Task 1: Class definition & data collection plan**
Define at least 8 vegetation classes (no upper limit) and explain how you will collect data for each class (locations, viewpoints, lighting, time). You must collect your own images and ensure each class has meaningful intra-class variation (angle, distance, occlusion, background).

### **Task 2: Dataset building & labeling**
Organize your dataset into a clear structure and label all images. Many campus plants have a nearby name plate, which you may use as a reliable source of ground-truth: photograph the sign to confirm the class, then capture multiple images of the plant from different angles, distances, and lighting conditions. You may also collect the same species from different locations to increase background diversity. Include sample photos per class, a short table of image counts, and basic sanity checks (duplicates, corrupted files, obvious label errors).

### **Task 3: Train a classifier**
Train a classifier to identify your vegetation classes using a traditional machine learning pipeline (e.g., Random Forest, SVM, Gradient Boosting, etc.). Deep learning approaches (such as neural networks) are explicitly excluded for this task. You must justify your key algorithmic choices, provide training evidence, and ensure your pipeline is fully reproducible with your code.

### **Task 4: Evaluation & error analysis**
Evaluate on a held-out test set and report accuracy, confusion matrix, and per-class metrics. Include qualitative examples of correct and incorrect predictions, and discuss typical failure modes (e.g., background bias, lighting shifts, similar-looking plants, viewpoint changes). Specifically, analyze how this failure modes relate to the limitations of your chosen feature extraction methods.

### **Task 5: Application**
Build a simple application that allows the user to upload or select an image and returns the predicted plant class. The application must run locally and include brief instructions on how to launch and use it.

Full dataset & cache file on https://connectpolyu-my.sharepoint.com/:u:/r/personal/24109859d_connect_polyu_hk/Documents/Assignment2_Code_24109859d_LI_Jianxi.7z?csf=1&web=1&e=bc9QKh