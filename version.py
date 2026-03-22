import subprocess
import sys

packages = [
    'numpy', 'pandas', 'scikit-learn', 'scikit-image', 
    'lightgbm', 'joblib', 'opencv-contrib-python', 
    'pillow', 'pillow-heif', 'matplotlib', 'gradio'
]

result = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], 
                       capture_output=True, text=True)

with open('requirements.txt', 'w') as f:
    for line in result.stdout.split('\n'):
        for pkg in packages:
            if line.lower().startswith(pkg.lower()):
                f.write(line + '\n')
                break
print("requirements.txt generated with the following packages:")
with open('requirements.txt', 'r') as f:
    print(f.read())