import os
import base64

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, 'data')
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
CHECKPOINTS_DIR = os.path.join(BASE_DIR, 'checkpoints')
SAMPLES_DIR = os.path.join(BASE_DIR, 'samples')

png1_b64 = (
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR4nGNgYAAAAAMAASsJTYQAAAAASUVORK5CYII='
)
png2_b64 = (
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR4nGNgYAAAAAMAASsJTYQAAAAASUVORK5CYII='
)


def ensure_dirs():
    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    os.makedirs(SAMPLES_DIR, exist_ok=True)


def write_sample_images():
    p1 = os.path.join(TRAIN_DIR, 'sample1.png')
    p2 = os.path.join(TRAIN_DIR, 'sample2.png')
    if not os.path.exists(p1):
        with open(p1, 'wb') as f:
            f.write(base64.b64decode(png1_b64))
    if not os.path.exists(p2):
        with open(p2, 'wb') as f:
            f.write(base64.b64decode(png2_b64))


def main():
    ensure_dirs()
    write_sample_images()
    print('Created directories:')
    print(' -', DATA_DIR)
    print(' -', TRAIN_DIR)
    print(' -', CHECKPOINTS_DIR)
    print(' -', SAMPLES_DIR)
    print('Created sample images (if they did not exist):')
    print(' -', os.path.join(TRAIN_DIR, 'sample1.png'))
    print(' -', os.path.join(TRAIN_DIR, 'sample2.png'))


if __name__ == '__main__':
    main()
