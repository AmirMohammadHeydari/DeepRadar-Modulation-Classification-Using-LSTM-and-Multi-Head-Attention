import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import mat73
import scipy.io
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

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

test_data = mat73.loadmat(r"...\X_test.mat")['X_test']
print('deep_radar_test_data shape', test_data.shape)  # (469200, 1024, 2)
print('deep_radar_test_data min,max',test_data.min(),test_data.max())
test_label = scipy.io.loadmat(r"...\Y_test.mat")['Y_test']
print('deep_radar_test_label shape', test_label.shape)  # (469200, 23)
test_ident = scipy.io.loadmat(r"...\lbl_test.mat")['lbl_test']
print('deep_radar_test_ident shape', test_ident.shape)  # (469200, 6)


allowed_classes = [1, 5, 9, 16, 22, 23]
allowed_classes_1 = [idx-1 for idx in allowed_classes]  
class_mask = np.isin(test_ident[:, 0], allowed_classes)
snr_mask = (test_ident[:, 1] >= 0) & (test_ident[:, 1] <= 15)
mask = class_mask & snr_mask
test_data_0 = test_data[mask]
test_label_0 = test_label[mask]
test_label_0 = test_label_0[:, allowed_classes_1]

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

test_ds = module_dataset(test_data_0, test_label_0, device = device, dtype = dtype)

batch_size = 128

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

model.load_state_dict(torch.load(r"...\best_model_attention.pth"))
model.eval() 

preds_list = []
labels_list = []

model.eval()
# optimizer.eval()
with torch.no_grad():
    for input,label in test_dl:
        pred = model(input)
        predicted = pred.argmax(1)
        labeled = label.argmax(1)
        preds_list.extend(predicted.to('cpu').numpy())
        labels_list.extend(labeled.to('cpu').numpy())

    # for input,label in test_dl:
    #     pred = model(input)
    #     predicted = pred.argmax(1)
    #     labeled = label.argmax(1)
    #     preds_list.extend(predicted.to('cpu').numpy())
    #     labels_list.extend(labeled.to('cpu').numpy())

preds_list = np.array(preds_list)
labels_list = np.array(labels_list)


cm = confusion_matrix(labels_list, preds_list, normalize = 'pred')


disp = ConfusionMatrixDisplay(confusion_matrix = cm.round(decimals = 3), display_labels = ['LFM' ,'Costas','Barker', 'P_code', 'NM','Noise'])
disp.plot()
plt.show()