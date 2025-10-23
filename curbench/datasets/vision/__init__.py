from .cifar10 import get_cifar10_dataset
from .cifar100 import get_cifar100_dataset
from .imagenet32 import get_imagenet32_dataset
from .tinyimagenet import get_tinyimagenet_dataset
from .imagenet import get_imagenet_dataset
from .animal10n import get_animal10n_dataset
from .utils import LabelNoise, LabelImbalance


data_dict = {
    'cifar10': get_cifar10_dataset,
    'cifar100': get_cifar100_dataset,
    'imagenet32': get_imagenet32_dataset,
    'tinyimagenet': get_tinyimagenet_dataset,
    'imagenet': get_imagenet_dataset,
    'animal10n': get_animal10n_dataset,
}


def get_dataset(data_name, data_root=None):
    """
    通用数据集加载接口
    data_name: str，例如 'tinyimagenet', 'cifar10-noise-0.4'
    data_root: str，可选，数据集根目录
    """
    assert not ('noise' in data_name and 'imbalance' in data_name), \
        'Assert Error: only support one setting from [standard, noise, imbalance]'

    # noise setting
    if 'noise' in data_name:
        try:
            parts = data_name.split('-')
            data_name = parts[0]
            noise_ratio = float(parts[-1])
        except:
            assert False, 'Assert Error: data_name should be [dataset]-noise-[ratio]'
        assert 0.0 <= noise_ratio <= 1.0, \
            'Assert Error: noise ratio should be in range of [0.0, 1.0]'
    else:
        noise_ratio = None

    # imbalance setting
    if 'imbalance' in data_name:
        try:
            parts = data_name.split('-')
            data_name = parts[0]
            imbalance_ratio = int(parts[-1])
        except:
            assert False, 'Assert Error: data_name should be [dataset]-imbalance-[ratio]'
        assert 1 <= imbalance_ratio <= 200, \
            'Assert Error: imbalance ratio should be in range of [1, 200]'
    else:
        imbalance_ratio = None

    # get standard, noisy or imbalanced dataset
    assert data_name in data_dict, \
        'Assert Error: data_name should be in ' + str(list(data_dict.keys()))

    # ✅ 支持 data_root 参数（关键修改）
    if data_root is not None:
        train_dataset, valid_dataset, test_dataset = data_dict[data_name](data_root)
    else:
        train_dataset, valid_dataset, test_dataset = data_dict[data_name]()

    # apply noise / imbalance if needed
    if noise_ratio:
        train_dataset = LabelNoise(train_dataset, noise_ratio, test_dataset.num_classes)
    if imbalance_ratio:
        train_dataset = LabelImbalance(train_dataset, imbalance_ratio, test_dataset.num_classes)
    
    return train_dataset, valid_dataset, test_dataset
