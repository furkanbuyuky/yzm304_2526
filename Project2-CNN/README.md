# CNN Tabanlı Görüntü Sınıflandırma ve Özellik Çıkarımı Projesi

Bu çalışma, evrişimli sinir ağları (Convolutional Neural Networks, CNN) kullanılarak görüntü sınıflandırma ve özellik çıkarımı yapılmasını amaçlayan derin öğrenme proje ödevi kapsamında hazırlanmıştır. Projede CIFAR-10 veri seti üzerinde dört farklı yaklaşım denenmiştir: LeNet-5 benzeri temel bir CNN, daha gelişmiş bir özel CNN, literatürde yaygın olarak kullanılan ResNet18 mimarisi ve CNN tabanlı özellik çıkarımı ile klasik makine öğrenmesi sınıflandırıcısını birleştiren hibrit bir model.

## 1. Giriş

Görüntü sınıflandırma, bilgisayarlı görü ve derin öğrenme alanlarının temel problemlerinden biridir. Bu problemde amaç, bir görüntünün içerdiği nesneyi veya ait olduğu sınıfı otomatik olarak belirlemektir. Evrişimli sinir ağları, görüntülerdeki yerel örüntüleri, kenarları, dokuları ve daha üst düzey görsel temsilleri hiyerarşik biçimde öğrenebildiği için görüntü sınıflandırma problemlerinde yaygın olarak kullanılmaktadır.

Bu projede temel amaç, farklı CNN tabanlı yaklaşımların aynı veri seti üzerindeki performanslarını karşılaştırmaktır. Bu amaçla öncelikle LeNet-5 yapısına benzer basit bir CNN modeli oluşturulmuş, ardından daha derin ve düzenlileştirme katmanları içeren gelişmiş bir özel CNN modeli tasarlanmıştır. Üçüncü model olarak `torchvision.models` kütüphanesinde hazır bulunan ResNet18 mimarisi kullanılmıştır. Son olarak, eğitilmiş bir CNN modeli özellik çıkarıcı olarak kullanılmış ve elde edilen özellik vektörleri klasik bir makine öğrenmesi modeli olan destek vektör makineleri (SVM) ile sınıflandırılmıştır.

Çalışmada kullanılan veri seti CIFAR-10'dur. CIFAR-10, 10 farklı sınıfa ait renkli görüntülerden oluşan yaygın bir benchmark veri setidir. Veri seti hem elle yazılmış CNN modellerini hem de hazır CNN mimarilerini karşılaştırmak için uygun bir yapıya sahiptir.

## 2. Yöntem

### 2.1. Veri Seti

Projede CIFAR-10 veri seti kullanılmıştır. Veri seti 50.000 eğitim ve 10.000 test görüntüsünden oluşmaktadır. Her görüntü 32x32 piksel boyutunda ve RGB formatındadır. Veri setinde toplam 10 sınıf bulunmaktadır:

- airplane
- automobile
- bird
- cat
- deer
- dog
- frog
- horse
- ship
- truck

Bu veri setinin seçilme nedeni, görüntü sınıflandırma çalışmalarında yaygın olarak kullanılan bir benchmark olması ve farklı model mimarilerinin aynı koşullar altında karşılaştırılmasına olanak sağlamasıdır.

### 2.2. Ön İşleme

Tüm modellerde CIFAR-10 görüntüleri PyTorch tensör formatına dönüştürülmüş ve veri setine ait ortalama ile standart sapma değerleri kullanılarak normalize edilmiştir. Eğitim verisi için ek olarak veri artırma uygulanmıştır. Kullanılan ön işleme adımları aşağıdaki gibidir:

| Veri Bölümü | Uygulanan İşlemler |
| --- | --- |
| Eğitim | `RandomHorizontalFlip`, `RandomCrop(32, padding=4)`, `ToTensor`, `Normalize` |
| Test | `ToTensor`, `Normalize` |

Normalizasyon için kullanılan değerler aşağıdaki gibidir:

```python
mean = (0.4914, 0.4822, 0.4465)
std = (0.2023, 0.1994, 0.2010)
```

Veri artırma yalnızca eğitim kümesine uygulanmıştır. Test kümesinde rastgele dönüşüm kullanılmamış, böylece değerlendirme sonuçlarının tutarlı olması amaçlanmıştır.

### 2.3. Model 1: LeNet-5 Benzeri Temel CNN

İlk model, LeNet-5 mimarisinden esinlenen basit bir CNN modelidir. Model tamamen elle yazılmıştır ve PyTorch'taki hazır CNN mimarilerinden biri kullanılmamıştır. Modelin temel amacı, evrişim, aktivasyon, havuzlama, düzleştirme ve tam bağlantılı katmanlardan oluşan klasik bir CNN akışını CIFAR-10 üzerinde denemektir.

Model mimarisi genel olarak aşağıdaki katmanlardan oluşmaktadır:

| Katman | Açıklama |
| --- | --- |
| `Conv2d(3, 6, kernel_size=5)` | RGB görüntülerden ilk düşük seviyeli özelliklerin çıkarılması |
| `ReLU` | Doğrusal olmayan aktivasyon |
| `AvgPool2d` | Uzamsal boyut azaltma |
| `Conv2d(6, 16, kernel_size=5)` | Daha yüksek seviyeli özelliklerin çıkarılması |
| `ReLU` | Doğrusal olmayan aktivasyon |
| `AvgPool2d` | Uzamsal boyut azaltma |
| `Flatten` | Özellik haritalarının vektöre dönüştürülmesi |
| `Linear` katmanları | Sınıflandırma |

Bu modelin kodu `models/lenet.py` dosyasında yer almaktadır.

### 2.4. Model 2: Geliştirilmiş Özel CNN

İkinci model de hazır bir CNN mimarisi kullanılmadan elle yazılmıştır. Bu modelde ilk modele göre daha güçlü bir temsil kapasitesi elde etmek amacıyla filtre sayıları artırılmış, daha fazla evrişim katmanı kullanılmış ve ağa batch normalization ile dropout katmanları eklenmiştir.

Bu modelde kullanılan temel iyileştirmeler şunlardır:

- Daha yüksek sayıda evrişim filtresi,
- Ardışık evrişim blokları,
- `BatchNorm2d` ile daha kararlı eğitim,
- `Dropout` ile aşırı öğrenmeyi azaltma,
- `MaxPool2d` ile uzamsal boyut azaltma,
- Daha güçlü bir tam bağlantılı sınıflandırıcı blok.

Modelin kodu `models/custom_cnn.py` dosyasında yer almaktadır.

### 2.5. Model 3: Hazır CNN Mimarisi Olarak ResNet18

Üçüncü model olarak `torchvision.models` kütüphanesinde bulunan ResNet18 mimarisi kullanılmıştır. ResNet mimarileri, residual bağlantılar sayesinde derin ağların daha etkili biçimde eğitilmesini sağlayan yaygın CNN mimarilerindendir. Bu çalışmada ResNet18 modelinin son tam bağlantılı katmanı CIFAR-10 veri setindeki 10 sınıfa uyarlanmıştır.

Deneylerde ImageNet üzerinde önceden eğitilmiş ağırlıkların kullanıldığı `pretrained` ayarı tercih edilmiştir. Böylece model, rastgele başlangıç yerine daha genel görsel temsillerden başlayarak CIFAR-10 veri setine uyarlanmıştır.

Modelin oluşturulması `models/transfer_model.py`, eğitimi ise `train_transfer.py` dosyasında gerçekleştirilmiştir.

### 2.6. Model 4: CNN Özellik Çıkarımı ve SVM ile Hibrit Model

Dördüncü modelde CNN mimarisi doğrudan sınıflandırıcı olarak değil, özellik çıkarıcı olarak kullanılmıştır. Bu amaçla eğitilmiş ResNet18 modelinin son sınıflandırma katmanından önceki 512 boyutlu özellik vektörleri elde edilmiştir. Ardından bu özellikler klasik bir makine öğrenmesi modeli olan doğrusal SVM ile sınıflandırılmıştır.

Hibrit model süreci aşağıdaki adımlardan oluşmaktadır:

1. Eğitilmiş ResNet18 modeli yüklenmiştir.
2. Modelin son sınıflandırma katmanı kullanılmadan, her görüntü için 512 boyutlu özellik vektörü çıkarılmıştır.
3. Eğitim ve test özellikleri `.npy` formatında kaydedilmiştir.
4. Eğitim özellikleri ile SVM modeli eğitilmiştir.
5. Test özellikleri üzerinde sınıflandırma performansı ölçülmüştür.

Kaydedilen özellik dosyaları:

| Dosya | Boyut |
| --- | --- |
| `outputs/hybrid/npy_features/train_features.npy` | 50000 x 512 |
| `outputs/hybrid/npy_features/train_labels.npy` | 50000 |
| `outputs/hybrid/npy_features/test_features.npy` | 10000 x 512 |
| `outputs/hybrid/npy_features/test_labels.npy` | 10000 |

Hibrit modelin kodu `train_hybrid.py` ve `utils/features.py` dosyalarında yer almaktadır. Bu model, ödev kapsamında istenen CNN ile özellik çıkarımı ve klasik makine öğrenmesi modeli ile sınıflandırma adımlarını karşılamaktadır. Hibrit modelin karşılaştırıldığı tam CNN modeli olarak aynı veri seti üzerinde eğitilen ResNet18 modeli kullanılmıştır.

### 2.7. Eğitim Ayarları

CNN tabanlı modellerde kayıp fonksiyonu olarak `nn.CrossEntropyLoss()` kullanılmıştır. Bu kayıp fonksiyonu, çok sınıflı sınıflandırma problemleri için uygun olduğu için tercih edilmiştir. Optimizasyon için Adam algoritması kullanılmıştır.

Kullanılan temel hiperparametreler aşağıdaki tabloda verilmiştir:

| Model | Optimizer / Sınıflandırıcı | Learning Rate | Epoch | Batch Size | Ek Bilgi |
| --- | --- | --- | --- | --- | --- |
| Model 1: LeNet-5 benzeri CNN | Adam | 0.001 | 15 | 128 | Temel CNN |
| Model 2: Geliştirilmiş özel CNN | Adam | 0.001 | 20 | 128 | BatchNorm ve Dropout |
| Model 3: ResNet18 | Adam | 0.001 | 12 | 128 | Pretrained ağırlıklar kullanıldı |
| Model 4: ResNet18 özellikleri + SVM | Linear SVM | - | - | 128 | 512 boyutlu CNN özellikleri |

### 2.8. Çalıştırma Adımları

Gerekli paketler aşağıdaki komut ile kurulabilir:

```bash
pip install -r requirements.txt
```

Modellerin eğitilmesi ve sonuçların üretilmesi için aşağıdaki komutlar kullanılabilir:

```bash
python train_lenet.py
python train_custom.py
python train_transfer.py --use-pretrained
python train_hybrid.py --classifier svm
python summarize_results.py
```

CIFAR-10 veri seti PyTorch `torchvision.datasets.CIFAR10` arayüzü üzerinden otomatik olarak indirilmektedir. Bu nedenle veri setinin elle indirilip depoya eklenmesi zorunlu değildir.

## 3. Bulgular

Deneyler sonucunda elde edilen test doğrulukları aşağıdaki tabloda verilmiştir.

| Model | Yaklaşım | Test Doğruluğu |
| --- | --- | ---: |
| Model 1 | LeNet-5 benzeri temel CNN | 0.6313 |
| Model 2 | Geliştirilmiş özel CNN | 0.8239 |
| Model 3 | ResNet18 pretrained CNN | 0.8386 |
| Model 4 | ResNet18 özellikleri + SVM | 0.8479 |

Sonuçlara göre en düşük performans LeNet-5 benzeri temel CNN modelinde elde edilmiştir. Geliştirilmiş özel CNN, temel modele göre belirgin bir performans artışı sağlamıştır. Hazır ResNet18 mimarisi, gelişmiş özel CNN modelinden daha yüksek doğruluk elde etmiştir. En yüksek test doğruluğu ise ResNet18 ile çıkarılan özelliklerin SVM sınıflandırıcısı ile kullanıldığı hibrit modelde elde edilmiştir.

### 3.1. Model 1 Sonuçları

| Metrik | Değer |
| --- | ---: |
| En iyi test doğruluğu | 0.6313 |
| Son epoch eğitim doğruluğu | 0.5991 |
| Son epoch test doğruluğu | 0.6313 |

İlgili çıktılar:

- `outputs/lenet/metrics.json`
- `outputs/lenet/training_curves.png`
- `outputs/lenet/confusion_matrix.png`

### 3.2. Model 2 Sonuçları

| Metrik | Değer |
| --- | ---: |
| En iyi test doğruluğu | 0.8239 |
| Son epoch eğitim doğruluğu | 0.7942 |
| Son epoch test doğruluğu | 0.8132 |

İlgili çıktılar:

- `outputs/custom_cnn/metrics.json`
- `outputs/custom_cnn/training_curves.png`
- `outputs/custom_cnn/confusion_matrix.png`

### 3.3. Model 3 Sonuçları

| Metrik | Değer |
| --- | ---: |
| En iyi test doğruluğu | 0.8386 |
| Son epoch eğitim doğruluğu | 0.8632 |
| Son epoch test doğruluğu | 0.8386 |

İlgili çıktılar:

- `outputs/resnet18/metrics.json`
- `outputs/resnet18/training_curves.png`
- `outputs/resnet18/confusion_matrix.png`

### 3.4. Model 4 Sonuçları

| Metrik | Değer |
| --- | ---: |
| Test doğruluğu | 0.8479 |
| Macro precision | 0.8474 |
| Macro recall | 0.8479 |
| Macro F1-score | 0.8475 |
| Weighted F1-score | 0.8475 |

Hibrit modelde sınıf bazlı performanslar incelendiğinde otomobil, gemi, kurbağa ve kamyon sınıflarında görece yüksek başarı elde edilmiştir. Kedi ve köpek sınıflarında ise performans daha düşüktür. Bu durum, CIFAR-10 veri setinde görsel olarak birbirine benzeyen hayvan sınıflarının ayırt edilmesinin daha zor olmasıyla açıklanabilir.

İlgili çıktılar:

- `outputs/hybrid/metrics.json`
- `outputs/hybrid/confusion_matrix.png`
- `outputs/hybrid/confusion_matrix.npy`
- `outputs/hybrid/npy_features/train_features.npy`
- `outputs/hybrid/npy_features/train_labels.npy`
- `outputs/hybrid/npy_features/test_features.npy`
- `outputs/hybrid/npy_features/test_labels.npy`

## 4. Tartışma

Elde edilen sonuçlar, model kapasitesi ve öğrenilen temsil gücü arttıkça CIFAR-10 üzerindeki sınıflandırma başarısının genel olarak yükseldiğini göstermektedir. LeNet-5 benzeri temel CNN modeli, evrişim ve havuzlama katmanlarını içeren temel bir mimari olmasına rağmen CIFAR-10 veri setinin çeşitliliği karşısında sınırlı kalmıştır. Bu modeldeki düşük filtre sayısı ve görece sığ yapı, karmaşık görüntü örüntülerinin yeterince güçlü temsil edilmesini zorlaştırmıştır.

Geliştirilmiş özel CNN modelinde doğruluğun önemli ölçüde artması, daha derin evrişim bloklarının, batch normalization kullanımının ve dropout ile düzenlileştirmenin sınıflandırma performansına olumlu katkı sağladığını göstermektedir. Bu model, temel CNN'e göre daha fazla özellik çıkarma kapasitesine sahiptir ve bu nedenle CIFAR-10 görüntülerindeki sınıflar arası farkları daha iyi öğrenebilmiştir.

ResNet18 modelinin gelişmiş özel CNN'den daha yüksek doğruluk elde etmesi beklenen bir sonuçtur. ResNet mimarisindeki residual bağlantılar, daha derin ağların daha kararlı eğitilmesini sağlar. Ayrıca önceden eğitilmiş ağırlıkların kullanılması, modelin genel görsel temsillerden yararlanmasına olanak tanımıştır. Bununla birlikte, CIFAR-10 görüntülerinin 32x32 boyutunda olması nedeniyle ImageNet için tasarlanmış standart ResNet18 yapısı bu veri seti için tamamen ideal değildir. CIFAR-10'a özel olarak ilk evrişim katmanının ve havuzlama yapısının uyarlanması, gelecekte daha yüksek performans sağlayabilir.

Hibrit modelin en yüksek test doğruluğunu elde etmesi, CNN ile çıkarılan yüksek seviyeli özelliklerin klasik bir makine öğrenmesi sınıflandırıcısı tarafından etkili biçimde kullanılabildiğini göstermektedir. ResNet18 özellikleri üzerinde eğitilen SVM modeli, doğrudan CNN sınıflandırıcısından biraz daha yüksek doğruluk elde etmiştir. Bu sonuç, özellikle iyi öğrenilmiş özellik temsillerinin doğrusal ayrıştırıcılar için de güçlü bir giriş uzayı oluşturabildiğini göstermektedir.

Çalışmanın bazı sınırlılıkları bulunmaktadır. Öncelikle, hiperparametre araması sistematik biçimde yapılmamıştır; öğrenme oranı, epoch sayısı, batch size ve dropout oranı sınırlı sayıda değer ile denenmiştir. Ayrıca ayrı bir validasyon kümesi kullanılmamış, sonuçlar eğitim ve test kümeleri üzerinden raporlanmıştır. Gelecek çalışmalarda eğitim verisinin bir kısmı validasyon için ayrılarak model seçimi daha sağlıklı yapılabilir. Bunun yanında learning rate scheduling, weight decay, farklı veri artırma stratejileri ve CIFAR-10'a özel ResNet uyarlamaları denenebilir.

Genel olarak sonuçlar, ödevin temel amacı olan CNN ile özellik çıkarımı ve sınıflandırma çalışmasını karşılamaktadır. Temel CNN, geliştirilmiş özel CNN, hazır CNN mimarisi ve hibrit CNN + klasik makine öğrenmesi yaklaşımı aynı veri seti üzerinde karşılaştırılmış; elde edilen bulgular model mimarisi ile sınıflandırma başarısı arasındaki ilişkiyi açık biçimde göstermiştir.

## 5. Proje Dosya Yapısı

```text
DL2_2/
├── models/
│   ├── lenet.py
│   ├── custom_cnn.py
│   └── transfer_model.py
├── utils/
│   ├── dataset.py
│   ├── features.py
│   ├── metrics.py
│   └── train_eval.py
├── train_lenet.py
├── train_custom.py
├── train_transfer.py
├── train_hybrid.py
├── summarize_results.py
├── requirements.txt
├── README.md
└── outputs/
    ├── lenet/
    ├── custom_cnn/
    ├── resnet18/
    └── hybrid/
```

## 6. Sonuç

Bu projede CIFAR-10 veri seti üzerinde dört farklı CNN tabanlı yaklaşım karşılaştırılmıştır. LeNet-5 benzeri temel model 0.6313 test doğruluğu elde ederken, geliştirilmiş özel CNN modeli 0.8239 doğruluğa ulaşmıştır. Hazır ResNet18 mimarisi 0.8386 doğruluk sağlamış, ResNet18 ile çıkarılan özelliklerin SVM ile sınıflandırıldığı hibrit model ise 0.8479 doğrulukla en başarılı yaklaşım olmuştur.

Bu sonuçlar, CNN mimarisinin derinliği, düzenlileştirme katmanları, önceden eğitilmiş modeller ve CNN tabanlı özellik çıkarımının görüntü sınıflandırma performansı üzerinde önemli etkileri olduğunu göstermektedir.
