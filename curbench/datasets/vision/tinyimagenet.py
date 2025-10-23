import os
import pickle
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, Subset
from torchvision import transforms


class TinyImageNet(Dataset):
    def __init__(self, root, train=True, transform=None, target_transform=None):
        """
        root: 完整路径，比如 /home/student/CurBench/data/tiny-imagenet-200
        train: True 使用训练集，False 使用验证集/测试集
        """
        self.root = root
        self.train = train
        self.transform = transform
        self.target_transform = target_transform

        # 数据目录
        self.data_dir = os.path.join(root, 'train' if train else 'val')
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f"File not found: {self.data_dir}")

        # 读取所有图片路径和标签
        self.images = []
        self.targets = []

        # 统一使用 wnids.txt 作为类别到索引的映射，确保 train/val 一致
        wnids_file = os.path.join(root, 'wnids.txt')
        if not os.path.exists(wnids_file):
            raise FileNotFoundError(f"File not found: {wnids_file}")
        with open(wnids_file, 'r') as f:
            wnids = [line.strip() for line in f if line.strip()]
        wnid_to_idx = {wnid: idx for idx, wnid in enumerate(wnids)}

        self.class_to_idx = wnid_to_idx

        if self.train:
            # 按 wnids.txt 的顺序读取 train 子目录，保证与 val 一致
            for wnid in wnids:
                cls_dir = os.path.join(self.data_dir, wnid, 'images')
                if not os.path.isdir(cls_dir):
                    # 某些下载缺失的类，跳过
                    continue
                for fname in os.listdir(cls_dir):
                    if fname.endswith('.JPEG'):
                        self.images.append(os.path.join(cls_dir, fname))
                        self.targets.append(wnid_to_idx[wnid])
        else:
            # val 使用 val_annotations.txt 中的文件名到 wnid 的映射
            val_annotations_file = os.path.join(self.data_dir, 'val_annotations.txt')
            if not os.path.exists(val_annotations_file):
                raise FileNotFoundError(f"File not found: {val_annotations_file}")
            with open(val_annotations_file, 'r') as f:
                lines = f.readlines()
            for line in lines:
                parts = line.strip().split('\t')
                if len(parts) < 2:
                    continue
                fname, wnid = parts[0], parts[1]
                # 只接受出现在 wnids.txt 的 wnid
                if wnid not in wnid_to_idx:
                    continue
                self.images.append(os.path.join(self.data_dir, 'images', fname))
                self.targets.append(wnid_to_idx[wnid])

    def __getitem__(self, index):
        img_path = self.images[index]
        target = self.targets[index]
        img = Image.open(img_path).convert('RGB')

        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return img, target

    def __len__(self):
        return len(self.images)


def get_tinyimagenet_dataset(data_root, valid_ratio=0.1):
    """
    返回 train / valid / test 数据集
    valid_ratio: 从训练集中划出多少比例作为验证集
    """
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.RandomCrop(64, padding=8),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    full_train_dataset = TinyImageNet(data_root, train=True, transform=train_transform)
    test_dataset = TinyImageNet(data_root, train=False, transform=test_transform)

    # 划分验证集
    num_train = len(full_train_dataset)
    indices = list(range(num_train))
    np.random.shuffle(indices)
    split = int(np.floor(valid_ratio * num_train))
    train_idx, valid_idx = indices[split:], indices[:split]

    train_dataset = Subset(full_train_dataset, train_idx)
    valid_dataset = Subset(full_train_dataset, valid_idx)

    # 设置属性
    for dataset in [train_dataset, valid_dataset, test_dataset]:
        dataset.__setattr__('name', 'tinyimagenet')
        dataset.__setattr__('num_classes', 200)
        dataset.__setattr__('image_size', 64)

    return train_dataset, valid_dataset, test_dataset


if __name__ == '__main__':
    # 测试
    dataset = TinyImageNet('/home/student/CurBench/data/tiny-imagenet-200', train=True)
    print(f"Total images: {len(dataset)}")
    img, label = dataset[0]
    print(f"Image size: {img.size}, Label: {label}")
