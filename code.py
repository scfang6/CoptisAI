import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator



df1 = df1.dropna(subset=["SMILES","CasRN"])
df2 = df2.dropna(subset=["SMILES","CasRN"])
df3 = df3.dropna(subset=["SMILES","CAS"])



morgan_gen = GetMorganGenerator(radius=2, fpSize=2048)

def smiles_to_fp(smiles):

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    fp = morgan_gen.GetFingerprint(mol)

    arr = np.array(fp)

    return arr


def build_data(df, smiles_col, cas_col):
    fps = []
    cas_list = []

    for _,row in df.iterrows():
        fp = smiles_to_fp(row[smiles_col])
        if fp is not None:
            fps.append(fp)
            cas_list.append(row[cas_col])

    return np.array(fps), np.array(cas_list)


pos_fp,pos_cas = build_data(df1,"SMILES","CasRN")
neg_fp,neg_cas = build_data(df2,"SMILES","CasRN")
hl_fp,hl_cas   = build_data(df3,"SMILES","CAS")




pos_train,pos_test,pos_train_cas,pos_test_cas = train_test_split(
    pos_fp,pos_cas,test_size=0.1,random_state=42
)

neg_train,neg_test,neg_train_cas,neg_test_cas = train_test_split(
    neg_fp,neg_cas,test_size=0.1,random_state=42
)

X_train = np.vstack([pos_train,neg_train])
y_train = np.array([1]*len(pos_train) + [0]*len(neg_train))

X_test = np.vstack([pos_test,neg_test])
y_test = np.array([1]*len(pos_test) + [0]*len(neg_test)

)

test_cas = np.concatenate([pos_test_cas,neg_test_cas])




class Dataset(torch.utils.data.Dataset):
    def __init__(self,X,y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self,idx):
        return torch.tensor(self.X[idx]).float(), torch.tensor(self.y[idx])


loader = torch.utils.data.DataLoader(
    Dataset(X_train,y_train),
    batch_size=256,
    shuffle=True
)



class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2048,512),
            nn.ReLU(),
            nn.Linear(512,256),
            nn.ReLU(),
            nn.Linear(256,128)
        )

    def forward(self,x):
        z = self.net(x)
        return nn.functional.normalize(z,p=2,dim=1)


model = Encoder()




class SupConLoss(nn.Module):
    def __init__(self,temp=0.07):
        super().__init__()
        self.temp = temp

    def forward(self,z,y):

        y = y.view(-1,1)
        mask = torch.eq(y,y.T).float()

        sim = torch.matmul(z,z.T)/self.temp

        logits_max,_ = torch.max(sim,dim=1,keepdim=True)
        sim = sim - logits_max.detach()

        exp_sim = torch.exp(sim)
        mask_eye = torch.eye(len(y)).to(z.device)

        exp_sim = exp_sim*(1-mask_eye)

        log_prob = sim - torch.log(exp_sim.sum(1,keepdim=True)+1e-8)

        mean_log = (mask*log_prob).sum(1)/(mask.sum(1)+1e-8)

        return -mean_log.mean()


criterion = SupConLoss()
optimizer = optim.Adam(model.parameters(),lr=1e-3)


for epoch in range(5000):

    total_loss = 0

    for x,y in loader:

        z = model(x)
        loss = criterion(z,y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    if epoch%500 == 0:
        print(f"epoch {epoch} loss {total_loss/len(loader):.4f}")




def embed(X):
    with torch.no_grad():
        return model(torch.tensor(X).float()).numpy()


train_emb = embed(X_train)
test_emb  = embed(X_test)
hl_emb    = embed(hl_fp)




pca = PCA(n_components=2)

train_2d = pca.fit_transform(train_emb)
test_2d  = pca.transform(test_emb)
hl_2d    = pca.transform(hl_emb)

train_pos_2d = train_2d[y_train==1]
train_neg_2d = train_2d[y_train==0]

test_pos_2d = test_2d[y_test==1]
test_neg_2d = test_2d[y_test==0]




def density_center(points):
    kde = KernelDensity(bandwidth=0.5).fit(points)
    score = kde.score_samples(points)
    return points[np.argmax(score)]

pos_center = density_center(train_pos_2d)



plt.figure(figsize=(6,5))

plt.scatter(train_pos_2d[:,0],train_pos_2d[:,1],
            alpha=0.3,label="Train Positive Set")

plt.scatter(train_neg_2d[:,0],train_neg_2d[:,1],
            alpha=0.3,label="Train Negative Set")

plt.scatter(test_pos_2d[:,0],test_pos_2d[:,1],
            marker="x",label="Test Positive Set")

plt.scatter(test_neg_2d[:,0],test_neg_2d[:,1],
            marker="x",label="Test Negative Set")

plt.legend()
plt.title("Embedding Space Distribution")
plt.xlabel("PC1")
plt.ylabel("PC2")

plt.savefig("fig1_projection.png",dpi=300)
plt.show()




plt.figure(figsize=(6,5))

plt.scatter(
    hl_2d[:,0],
    hl_2d[:,1],
    label="Huanglian Compounds"
)

plt.scatter(
    pos_center[0],
    pos_center[1],
    s=200,
    marker="*",
    color="red",
    label="Anti-inflammatory Center"
)

plt.legend()
plt.title("Huanglian Compound Embedding Space Distribution")
plt.xlabel("PC1")
plt.ylabel("PC2")

plt.savefig("fig2_huanglian.png",dpi=300)
plt.show()



test_all_2d = np.vstack([test_pos_2d,test_neg_2d])
test_labels = y_test

dist_test = np.linalg.norm(test_all_2d - pos_center,axis=1)
order_test = np.argsort(dist_test)

topk = 5
idxs = order_test[:topk]

# 对应中文名（注意顺序和hl_fp一致）
hl_names = df3.loc[df3["SMILES"].notna(), "中文名"].values

hl_top5_df = pd.DataFrame({
    "rank": np.arange(1,topk+1),
    "dist": dist_hl[idxs],
    "CAS": hl_cas[idxs],
    "中文名": hl_names[idxs]
})

print("\n===== Test TOP5 =====")
print(test_top5_df)



dist_hl = np.linalg.norm(hl_2d - pos_center,axis=1)
order_hl = np.argsort(dist_hl)

topk = min(5,len(order_hl))
idxs = order_hl[:topk]

hl_top5_df = pd.DataFrame({
    "rank": np.arange(1,topk+1),
    "dist": dist_hl[idxs],
    "CAS": hl_cas[idxs],
    "中文名": hl_names[idxs]
})

print("\n===== Huanglian TOP5 =====")
print(hl_top5_df)

