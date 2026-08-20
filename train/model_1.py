import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import mat73
import scipy.io

if torch.cuda.is_available():
    device = 'cuda'
    print('cuda is availabel')
    dtype = torch.float
elif torch.backends.mps.is_available():
    device = 'mps'
    print('mps is availabel')
    dtype = torch.float
else:
    device = 'cpu'
    print('here just cpu')
    dtype = torch.float

train_data = mat73.loadmat(r"...\X_train.mat")['X_train']
print('deep_radar_train_data shape', train_data.shape)  # (469200, 1024, 2)
print('deep_radar_train_data min,max',train_data.min(),train_data.max())
train_label = scipy.io.loadmat(r"...\Y_train.mat")['Y_train']
print('deep_radar_train_label shape', train_label.shape)  # (469200, 23)
train_ident = scipy.io.loadmat(r"...\lbl_train.mat")['lbl_train']
print('deep_radar_train_ident shape', train_ident.shape)  # (469200, 6)

allowed_classes = [1, 5, 9, 16, 22, 23]
allowed_classes_1 = [idx-1 for idx in allowed_classes]  

class_mask = np.isin(train_ident[:, 0], allowed_classes)
#arr[True, Flase,...](469200,)
snr_mask = (train_ident[:, 1] >= 0) & (train_ident[:, 1] <= 15)
#arr[True, Flase,...](469200,)
mask = class_mask & snr_mask
#arr[True, Flase,...](469200,)

train_data_0 = train_data[mask]
#(57600, 1024, 2)
train_label_0 = train_label[mask]
#(57600, 23)

train_label_0 = train_label_0[:, allowed_classes_1]
#(57600, 6)

train_data_0, test_data_0, train_label_0, test_label_0 = train_test_split(train_data_0, train_label_0, test_size=0.1)

print(f'train data shape: {train_data_0.shape}, test data shape: {test_data_0.shape}')


class module_dataset(Dataset):
    def __init__(self, data , label, dtype = torch.float, device = 'cpu'):
        self.labels = torch.tensor(label, dtype = dtype)
        self.data = torch.tensor(data, dtype = dtype)
        self.device = device
        self.max = self.data.abs().max()
        self.min = self.data.abs().min()
    
    def __len__(self):
        return self.labels.shape[0]

    def __getitem__(self, idx): 
        data_indx = self.data[idx]       
        label = self.labels[idx]
        
        return data_indx.to(self.device), label.to(self.device)    

train_ds = module_dataset(train_data_0, train_label_0, device = device, dtype = dtype)
test_ds = module_dataset(test_data_0, test_label_0, device = device, dtype = dtype)

batch_size = 128

train_dl = DataLoader(train_ds, batch_size = batch_size, drop_last=True, shuffle = True)
test_dl = DataLoader(test_ds, batch_size = batch_size, drop_last=False, shuffle = False)

class SimpleLSTM (nn.Module):
    def __init__(self):
        super(SimpleLSTM,self).__init__()
    
        # start
        self.lstm_1 = nn.LSTM(2, 256, num_layers = 3, batch_first = True, bidirectional = False, dropout = 0.2)

        self.flatten = nn.Flatten()
        

        self.attention = nn.MultiheadAttention(64, 8)
        
        self.fc_1 = nn.Linear(256, 64)
        
        self.fc_2 = nn.Linear(256, 64)
        self.fc_3 = nn.Linear(256, 64)
        self.fc_4 = nn.Linear(256, 64)
        
        self.fc_5 = nn.Linear(64, 6)
        self.fc_6 = nn.Linear(256, 64)

        self.softmax = nn.Softmax(dim = 1)
        self.relu = nn.ReLU()

        #self.len = int(1024/5)

        
        
    
    def forward(self,x):
        lenth_input = x.shape[1]

        len_25 = int(lenth_input * 0.25)  
        len_50 = int(lenth_input * 0.50)  
        len_75 = int(lenth_input * 0.75)  
        len_100 = int(lenth_input * 1.00)  

        # start
        x,_ = self.lstm_1(x)

        # x_1 = self.relu(self.fc_1(self.flatten(x[:,1 * self.len,:])))
        # x_2 = self.relu(self.fc_1(self.flatten(x[:,2 * self.len,:])))
        # x_3 = self.relu(self.fc_1(self.flatten(x[:,3 * self.len,:])))
        # x_4 = self.relu(self.fc_1(self.flatten(x[:,4 * self.len,:])))

        x_1 = self.relu(self.fc_1(self.flatten(x[:, len_25-1, :])))  
        x_2 = self.relu(self.fc_1(self.flatten(x[:, len_50-1, :])))  
        x_3 = self.relu(self.fc_1(self.flatten(x[:, len_75-1, :])))  
        x_4 = self.relu(self.fc_1(self.flatten(x[:, len_100-1, :])))  

        x = torch.concat([x_1,x_2,x_3,x_4],axis = 1)

        q = self.relu(self.fc_2(x))      
        v = self.relu(self.fc_3(x))
        k = self.relu(self.fc_4(x))

        # print(a.shape)
        x = self.fc_6(x)
        aten,_ = self.attention(q, v, k)
        
        return self.softmax(self.fc_5(self.relu(x+aten)))
        
model = SimpleLSTM().to(device)

# state_dict = torch.load(r"D:\124\2_DNN_spectrum\2_classification_radars_modulation\model\2_sh_lstm\best_model_attention.pth")

# state_dict = {k: v for k, v in state_dict.items() if k != 'fc_5.weight' and k != 'fc_5.bias'}

# model.load_state_dict(state_dict, strict=False)  # strict=False اجازه می‌دهد که فقط لایه‌های موجود بارگذاری شوند

# nn.init.xavier_uniform_(model.fc_5.weight)
# nn.init.zeros_(model.fc_5.bias)

model.load_state_dict(torch.load(r"...\best_model_attention.pth"))


class trainLoop():
    def __init__(self, train_dl, test_dl, model, loss_fn, optimizer, scheduler=None, no_schedule=True):
        self.best_accuracy = 0
        self.train_dl = train_dl
        self.test_dl = test_dl
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.no_schedule = no_schedule

    def __call__(self, epochs):
        for t in range(epochs):
            print(f"Epoch {t+1}\n-------------------------------")
            
            self.train()          
            self.test()

            print(f"Learning Rate at epoch {t+1}: {self.optimizer.param_groups[0]['lr']}")

            if self.scheduler:
                self.scheduler.step()
    
    def train(self):
        self.model.train()
        if self.no_schedule:
            self.optimizer.train()
        
        size = len(self.train_dl.dataset)
        for batch, (X, y) in enumerate(self.train_dl):
            self.optimizer.zero_grad()
            X.to(device)
    
            pred = self.model(X)
            loss = self.loss_fn(pred, y)
    
            loss.backward()       
            self.optimizer.step()
            
            if batch % 100 == 0 and batch != 0:
                loss, current = loss.item(), (batch + 1) * len(X)
                print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")
        scheduler.step()

    def test(self, state='test'):
        self.model.eval()
        if self.no_schedule:
            self.optimizer.train()
        
        size = len(self.test_dl.dataset)
        num_batches = len(self.test_dl)
    
        test_loss, correct = (0, 0)
        with torch.no_grad():
            for X, y in self.test_dl:
                pred = self.model(X)
                test_loss += self.loss_fn(pred, y).item()
                correct += (pred.argmax(1) == torch.argmax(y, dim=1)).type(torch.float).sum().item()
    
        test_loss /= num_batches
        correct /= size
        
        print(f"{state}: Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f}")
        
        if self.best_accuracy < (correct * 100):
            self.best_accuracy = (correct * 100)
            torch.save(self.model.state_dict(), 'best_model_attention.pth')
            print(f"best accuracy = {self.best_accuracy}%")

loss_fn = nn.CrossEntropyLoss(reduction = 'sum')
# optimizer = sf.AdamWScheduleFree(model.parameters(), lr = 2e-3)

optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
#scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-6)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25, eta_min=1e-7)

loop = trainLoop(train_dl, test_dl, model, loss_fn, optimizer, no_schedule = False)

loop(2000)