# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torchvision.transforms as transforms


# class TestNet(nn.Module):
#     def __init__(self):
#         super(TestNet, self).__init__()
#         self.GrayScale = transforms.Compose([transforms.Grayscale(num_output_channels=1)])
#         self.GaussianFilter1 = transforms.GaussianBlur(kernel_size=3, sigma=0.5)
#         self.GaussianFilter2 = transforms.GaussianBlur(kernel_size=3, sigma=0.7)
#         self.GaussianFilter3 = transforms.GaussianBlur(kernel_size=3, sigma=0.9)
#         self.GaussianFilter4 = transforms.GaussianBlur(kernel_size=3, sigma=1.1)
#         self.GaussianFilter5 = transforms.GaussianBlur(kernel_size=3, sigma=1.3)
#         self.GaussianFilter6 = transforms.GaussianBlur(kernel_size=3, sigma=1.5)
#         self.x1 = nn.Conv2d(in_channels=9, out_channels=128, kernel_size=5, padding=2, stride=1)
#         self.x2 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1, stride=2, groups=128)
#         self.x3 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=5, padding=2, stride=1)
#         self.x4 = nn.MaxPool2d(kernel_size=2, stride=2)
#         self.x5 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1, stride=1)
#         self.x6 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=5, padding=0, stride=2, groups=256)
#         self.x7 = nn.Conv2d(in_channels=256, out_channels=512, kernel_size=1, padding=0, stride=1)
#         self.x8 = nn.AvgPool2d(kernel_size=2)
#         self.x9 = nn.Linear(1 * 1 * 512, 512)
#         self.x10 = nn.Linear(512, 10)

#     def forward(self, x):
#         # convert to grayscale
#         g = self.GrayScale(x)

#         # apply Gaussian filters
#         g1 = self.GaussianFilter1(g)
#         g2 = self.GaussianFilter2(g)
#         g3 = self.GaussianFilter3(g)
#         g4 = self.GaussianFilter4(g)
#         g5 = self.GaussianFilter5(g)
#         g6 = self.GaussianFilter6(g)

#         # concatenate original + filtered images
#         x = torch.cat((x, g1, g2, g3, g4, g5, g6), dim=1)

#         # CNN layers
#         x = F.relu(self.x1(x))
#         x = F.relu(self.x2(x))
#         x = F.relu(self.x3(x))
#         x = self.x4(x)
#         x = F.relu(self.x5(x))
#         x = F.relu(self.x6(x))
#         x = F.relu(self.x7(x))

#         # average pooling
#         x = self.x8(x)

#         # flatten
#         x = torch.flatten(x, 1)

#         # fully connected layers
#         x = F.relu(self.x9(x))
#         x = self.x10(x)
#         return x
#=====================================================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
class Netbt1(nn.Module):
    def __init__(self):
        super(Netbt1, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=9, out_channels=128, kernel_size=5, padding=2, stride=1)
        self.conv2 = nn.Conv2d(in_channels=128, out_channels=64, kernel_size=3, padding=1, stride=2)
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=5, padding=2, stride=1)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv4 = nn.Conv2d(in_channels= 128, out_channels= 256, kernel_size= 3, padding= 1, stride= 1)
        self.conv5 = nn.Conv2d(in_channels= 256, out_channels= 128, kernel_size= 5, padding= 0, stride= 2)
        self.conv6 = nn.Conv2d(in_channels= 128, out_channels= 512, kernel_size= 1, padding= 0, stride= 1)
        # giam 26 ->7
        self.avgpool = torch.nn.AdaptiveAvgPool2d(output_size=2) # tai thoi diem 512 , arg se tinh tong roi chia / (h*2) / goi la arg pooling
        self.conv7 = nn.Conv2d(in_channels= 512, out_channels= 1024, kernel_size= 1, padding= 0, stride= 2)
        
        # c1 -> p1(arg)
        # c2 -> p2(arg) 
        # c3 -> p3(arg)
        # dau ra 512 , co so 10 ( Cifa 10)
        self.fc = nn.Linear(1024,10)

    def forward(self, x):

        # convert to grayscale
        x_gray = TF.rgb_to_grayscale(x)
        #torchvision.transforms.GaussianBlur(kernel_size, sigma=(0.1, 2.0)) / 2 chieu x , y thuong bang nhau
        # tang 0.2 moi lan
        Gau1 = T.GaussianBlur(kernel_size=3 , sigma=(0.5, 0.5))
        Gau2 = T.GaussianBlur(kernel_size=3 , sigma=(0.7, 0.7))
        Gau3 = T.GaussianBlur(kernel_size=3 , sigma=(0.9, 0.9))
        Gau4 = T.GaussianBlur(kernel_size=3 , sigma=(1.1, 1.1))
        Gau5 = T.GaussianBlur(kernel_size=3 , sigma=(1.3, 1.3))
        Gau6 = T.GaussianBlur(kernel_size=3 , sigma=(1.5, 1.5))
        x_Gau1 = Gau1(x_gray)
        x_Gau2 = Gau2(x_gray)
        x_Gau3 = Gau3(x_gray)
        x_Gau4 = Gau4(x_gray)
        x_Gau5 = Gau5(x_gray)
        x_Gau6 = Gau6(x_gray)
        x = torch.cat((x,x_Gau1 , x_Gau2, x_Gau3, x_Gau4, x_Gau5, x_Gau6) , dim =1)  
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        # max polling k can relu
        x = self.maxpool(x)
        x = F.relu(self.conv4(x))
        x = F.relu(self.conv5(x))
        x = F.relu(self.conv6(x))
        x = self.avgpool(x)
        x = F.relu(self.conv7(x))
        x  = x.view(x.size(0) , -1)
        print(x.size())
        # phai 1d
        x = self.fc(x) # loi kich thuoc tensor
        # arg pool  de pull ve mang 1 chieu / dung ham 2d de dua ve 
        # 26 phai giam xuong 7 
        
        return x

# dowsize mang thiet ke lai
class moduleLeDF(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super().__init__()
        # Depthwise conv: giữ số kênh, groups = in_channels
        self.dw = nn.Conv2d(in_channels=in_channels,out_channels=in_channels,kernel_size=kernel_size,
        stride=stride,
            padding=padding,
        )
        # Pointwise conv: trộn kênh, đổi số kênh
        self.pw = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        
    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        return x

# from torchsummary import summary
# net = Net()
# net.to(device)
# summary(net, (3, 32, 32))
# train du 5 class 
class NetBT2(nn.Module):
    def __init__(self, ):
        super().__init__()