import torch
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
from torchvision import transforms
import os
import numpy as np
from PIL import Image
import random


def get_dataloader(
        data_root='data',
        split='train',
        n_per_class=1,
        image_size=224,
        num_workers=0,
        ):
    
    if split == 'train':

        kaggle = KaggleDataset_train(
            data_root=os.path.join(data_root, 'train'), 
            size=image_size,
            )

        output_dataloader = DataLoader(
            dataset=kaggle,
            batch_size=n_per_class,
            shuffle=True,
            num_workers=num_workers,
            drop_last=True,
        )

    else:

        kaggle = KaggleDataset_test(
            data_root=os.path.join(data_root, 'test'), 
            size=image_size,
            )

        output_dataloader = DataLoader(
            dataset=kaggle,
            batch_size=n_per_class,
            shuffle=False,
            num_workers=num_workers,
            drop_last=False,
        )

    return output_dataloader


class KaggleDataset_train(Dataset):
    def __init__(self, data_root, size=224):

        self.size = size
        self.data_root = data_root

        self.label_0 = os.listdir(os.path.join(self.data_root, '0'))
        self.label_1 = os.listdir(os.path.join(self.data_root, '1'))
        self.label_2 = os.listdir(os.path.join(self.data_root, '2'))
        self.label_3 = os.listdir(os.path.join(self.data_root, '3'))
        self.label_4 = os.listdir(os.path.join(self.data_root, '4'))

        self.len_0 = len(self.label_0)
        self.len_1 = len(self.label_1)
        self.len_2 = len(self.label_2)
        self.len_3 = len(self.label_3)
        self.len_4 = len(self.label_4)

        self.count_1 = 0
        self.count_2 = 0
        self.count_3 = 0
        self.count_4 = 0

        self.image_transform = transforms.Compose([
            transforms.Resize((self.size, self.size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        
        print('train_dataset len:', self.len_0 + self.len_1 + self.len_2 + self.len_3 + self.len_4)

    def __len__(self):
        return len(self.label_0)

    def __getitem__(self, idx):

        file_name_0 = os.path.join(self.data_root, '0', self.label_0[idx])
        image_0 = Image.open(file_name_0).convert('RGB')
        image_0 = self.image_transform(image_0)
        
        file_name_1 = os.path.join(self.data_root, '1', self.label_1[self.count_1])  
        image_1 = Image.open(file_name_1).convert('RGB')
        image_1 = self.image_transform(image_1)
        self.count_1 = self.count_1 + 1
        if self.count_1 == self.len_1:
            random.shuffle(self.label_1)
            self.count_1 = 0

        file_name_2 = os.path.join(self.data_root, '2', self.label_2[self.count_2])  
        image_2 = Image.open(file_name_2).convert('RGB')
        image_2 = self.image_transform(image_2)
        self.count_2 = self.count_2 + 1
        if self.count_2 == self.len_2:
            random.shuffle(self.label_2)
            self.count_2 = 0

        file_name_3 = os.path.join(self.data_root, '3', self.label_3[self.count_3])  
        image_3 = Image.open(file_name_3).convert('RGB')
        image_3 = self.image_transform(image_3)
        self.count_3 = self.count_3 + 1
        if self.count_3 == self.len_3:
            random.shuffle(self.label_3)
            self.count_3 = 0

        file_name_4 = os.path.join(self.data_root, '4', self.label_4[self.count_4])  
        image_4 = Image.open(file_name_4).convert('RGB')
        image_4 = self.image_transform(image_4)
        self.count_4 = self.count_4 + 1
        if self.count_4 == self.len_4:
            random.shuffle(self.label_4)
            self.count_4 = 0

        image = torch.stack([image_0, image_1, image_2, image_3, image_4], dim=0)

        label = torch.Tensor([0, 1, 2, 3, 4])

        file_name = [file_name_0, file_name_1, file_name_2, file_name_3, file_name_4]

        return {
            'images': image,
            'labels': label,
            'ids': file_name,
            }


class KaggleDataset_test(Dataset):
    def __init__(self, data_root, size=224):

        self.size = size
        self.data_root = data_root

        self.label_0 = os.listdir(os.path.join(self.data_root, '0'))
        self.label_1 = os.listdir(os.path.join(self.data_root, '1'))
        self.label_2 = os.listdir(os.path.join(self.data_root, '2'))
        self.label_3 = os.listdir(os.path.join(self.data_root, '3'))
        self.label_4 = os.listdir(os.path.join(self.data_root, '4'))

        self.samples = self.label_0 + self.label_1 + self.label_2 + self.label_3 + self.label_4

        self.image_transform = transforms.Compose([
            transforms.Resize((self.size, self.size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        
        print('test_dataset len:', len(self.samples))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        if idx < len(self.label_0):
            file_name = os.path.join(self.data_root, '0', self.samples[idx])
            image = Image.open(file_name).convert('RGB')
            image = self.image_transform(image)
            label = torch.Tensor([0])
        elif idx < len(self.label_0) + len(self.label_1):
            file_name = os.path.join(self.data_root, '1', self.samples[idx])
            image = Image.open(file_name).convert('RGB')
            image = self.image_transform(image)
            label = torch.Tensor([1])
        elif idx < len(self.label_0) + len(self.label_1) + len(self.label_2):
            file_name = os.path.join(self.data_root, '2', self.samples[idx])
            image = Image.open(file_name).convert('RGB')
            image = self.image_transform(image)
            label = torch.Tensor([2])
        elif idx < len(self.label_0) + len(self.label_1) + len(self.label_2) + len(self.label_3):
            file_name = os.path.join(self.data_root, '3', self.samples[idx])
            image = Image.open(file_name).convert('RGB')
            image = self.image_transform(image)
            label = torch.Tensor([3])
        else:
            file_name = os.path.join(self.data_root, '4', self.samples[idx])
            image = Image.open(file_name).convert('RGB')
            image = self.image_transform(image)
            label = torch.Tensor([4])


        return {
            'images': image,
            'labels': label,
            'ids': file_name,
            }