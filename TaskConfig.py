"""Dataset metadata and dependency-free helpers for MedMNIST NPZ files."""

import json
import os
from pathlib import Path

import numpy as np


TASK_CONFIGS = {
    'mnist': {'classes_n': 10, 'channels': 1, 'size': 28, 'source': 'torchvision'},
    'fashion': {'classes_n': 10, 'channels': 1, 'size': 28, 'source': 'torchvision'},
    'cifar10': {'classes_n': 10, 'channels': 3, 'size': 32, 'source': 'torchvision'},
    'cifar100': {'classes_n': 100, 'channels': 3, 'size': 32, 'source': 'torchvision'},
    'pathmnist': {
        'classes_n': 9, 'channels': 3, 'size': 28, 'source': 'medmnist',
        'npz_path': 'samples/medmnist/pathmnist.npz',
    },
    'bloodmnist': {
        'classes_n': 8, 'channels': 3, 'size': 28, 'source': 'medmnist',
        'npz_path': 'samples/medmnist/bloodmnist.npz',
    },
}


def get_task_config(task):
    try:
        return TASK_CONFIGS[task]
    except KeyError as exc:
        raise ValueError(f'Unsupported task: {task}') from exc


def get_medmnist_npz_path(task, root='.'):
    config = get_task_config(task)
    if config['source'] != 'medmnist':
        raise ValueError(f'{task} is not a MedMNIST task.')
    return Path(root) / config['npz_path']


def load_medmnist_split(task, split='train', root='.'):
    """Load one official split as NCHW uint8 images and flat integer labels."""
    if split not in ('train', 'val', 'test'):
        raise ValueError(f'Unsupported MedMNIST split: {split}')
    npz_path = get_medmnist_npz_path(task, root)
    if not npz_path.exists():
        raise FileNotFoundError(
            f'Missing {npz_path}. Download it with the medmnist package before data partition.'
        )
    with np.load(str(npz_path), allow_pickle=False) as data:
        images = data[f'{split}_images']
        labels = data[f'{split}_labels'].reshape(-1).astype(np.int64, copy=False)
    if images.ndim == 3:
        images = images[..., None]
    if images.ndim != 4 or images.shape[0] != len(labels):
        raise ValueError(f'Invalid arrays in {npz_path}: images={images.shape}, labels={labels.shape}')
    config = get_task_config(task)
    expected_shape = (len(labels), config['size'], config['size'], config['channels'])
    if images.shape != expected_shape:
        raise ValueError(f'Unexpected image shape in {npz_path}: {images.shape}; expected {expected_shape}')
    if len(labels) and (labels.min() < 0 or labels.max() >= config['classes_n']):
        raise ValueError(f'Labels in {npz_path} exceed the configured class range.')
    return images.transpose(0, 3, 1, 2), labels


def compute_channel_stats(images, batch_size=1024):
    """Compute RGB/grayscale normalization statistics without a full float copy."""
    if images.ndim != 4 or images.shape[1] not in (1, 3):
        raise ValueError(f'Expected NCHW images, got {images.shape}')
    channel_sum = np.zeros(images.shape[1], dtype=np.float64)
    channel_square_sum = np.zeros(images.shape[1], dtype=np.float64)
    pixel_count = images.shape[0] * images.shape[2] * images.shape[3]
    if pixel_count == 0:
        raise ValueError('Cannot compute normalization statistics from an empty split.')
    for start in range(0, images.shape[0], batch_size):
        batch = images[start:start + batch_size].astype(np.float64) / 255.0
        channel_sum += batch.sum(axis=(0, 2, 3))
        channel_square_sum += np.square(batch).sum(axis=(0, 2, 3))
    mean = channel_sum / pixel_count
    variance = np.maximum(channel_square_sum / pixel_count - np.square(mean), 0.0)
    return tuple(mean.tolist()), tuple(np.sqrt(variance).tolist())


def get_medmnist_normalization(task, root='.', train_images=None):
    """Load cached train-split statistics or compute and atomically cache them."""
    npz_path = get_medmnist_npz_path(task, root)
    stat = npz_path.stat()
    cache_path = npz_path.with_name(f'{task}_train_stats.json')
    if cache_path.exists():
        try:
            with cache_path.open('r', encoding='utf-8') as file:
                cached = json.load(file)
            if (cached.get('source_size') == stat.st_size and
                    cached.get('source_mtime_ns') == stat.st_mtime_ns):
                return tuple(cached['mean']), tuple(cached['std'])
        except (OSError, ValueError, KeyError, TypeError):
            pass
    if train_images is None:
        train_images, _ = load_medmnist_split(task, 'train', root)
    mean, std = compute_channel_stats(train_images)
    payload = {
        'task': task,
        'split': 'train',
        'source_size': stat.st_size,
        'source_mtime_ns': stat.st_mtime_ns,
        'mean': mean,
        'std': std,
    }
    temporary_path = cache_path.with_suffix(f'.{os.getpid()}.tmp')
    with temporary_path.open('w', encoding='utf-8') as file:
        json.dump(payload, file, indent=2)
    os.replace(str(temporary_path), str(cache_path))
    return mean, std
