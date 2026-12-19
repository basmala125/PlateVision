# PlateVision DL | Desktop + Jupyter

افتح المجلد في VS Code. من Terminal شغّل الأمرين في نفس بيئة Python 3.12.

```powershell
python -m pip install -r requirements.txt
python gui.py
```

يمكنك كذلك تشغيل Start_GUI.bat في ويندوز بعد تثبيت المكتبات. الواجهة تعمل محليًا. الدفتر مستقل عنها.

- من Compare images اختار اسم ملف أو استخدم Next وRandom. لحفظ مقارنة اختر All images ثم Save PNG، أو حدد طريقة واحدة للحفظ.
- استخدم Open image لفتح صورة مقصوصة للوحة. لا يوجد كاشف لموقع اللوحة في صورة سيارة كاملة. لن تظهر مقاييس الجودة لصورة بلا مرجع.
- Image metrics & OCR يعرض تفاصيل كل طريقة. علامة ? تعني عدم الثقة. الشرطة تعني أن القيمة غير متاحة.
- Dataset results يعرض المتوسطات المحفوظة. زر Recalculate يعيد حساب الجداول و12 مثالًا. أغلق أي CSV مفتوح في Excel أولًا ولا تشغل التقييم من الدفتر والواجهة معًا.
- شغّل الدفتر لإعادة رسم comparison.png. التقرير والعرض يعكسان التشغيل المرفق ومحتواهما النصي ثابت.
- في الدفتر اختر index من 0 إلى 999. أول 500 زوج من النسخة السابقة، ثم 500 زوج من بقية الأسماء دون تكرار. لا تستخدم أيًا منها لتدريب نموذج لاحق أو ضبط إعداداته.
- المجموع 9000 صف. دقة OCR محسوبة على 37 لوحة فقط. الطريقة الثامنة هي Residual U-Net. قارئ الحروف ما زال كلاسيكيًا.


## نموذج استعادة الصورة

النموذج مدرّب بالفعل داخل best.pt. شغّل gui.py أو الدفتر مباشرة بعد تثبيت المكتبات. لا تحتاج كارت شاشة للتشغيل. لا تنقل ملف الأوزان وحده، فهو يحتاج تعريف الشبكة في model.py. لا تقم بتشغيل التدريب أثناء التقييم.

- افتح Compare images لمشاهدة Residual U-Net بجوار المرجع. اختارها من قائمة الحفظ ثم Save PNG. التفاصيل في Image metrics & OCR والنتائج المجمعة في Dataset results.
- الملف model.py يستخدم PixelUnshuffle لتجميع كل مربع 4×4 في 16 قناة ثم يمر بمستويين من خفض الدقة. يفك الترميز باستخدام وصلات بين المستويات المتناظرة. يعيد PixelShuffle ترتيب القنوات إلى بكسلات، ثم تضاف خريطة التصحيح إلى المدخل. تُحصر النتيجة في المجال المسموح.
- شغّل python verify.py لفحص الملفات والتأكد من عدم تطابق محتوى أي ملف بين المجموعات وتجربة الاستدلال. الفحص لا يستبعد لقطات مختلفة لنفس السيارة.
- train.txt يضم 7000 زوج، val.txt يضم 1000 زوج، sample.txt يضم 1000 زوج اختبار. تم إنشاء التقسيم باستخدام split.py من الأرشيف الكامل في المجلد الأب. لا تشغّل split.py أثناء الاستخدام العادي.
- أثناء التدريب نستخدم رقعة عشوائية متطابقة الموضع بحجم 48×48 من كل زوج في كل دورة. التحقق والاختبار على كامل الصورة 224×112. يستخدم التدريب L1 مع 0.2 مضروبة في (1 − SSIM) على نوافذ 8×8. التقييم النهائي يستخدم SSIM من scikit-image. الخسارة على الرقع لا تقارن مباشرة بخسارة التحقق على الصور الكاملة.

### إعادة التدريب الاختيارية من Terminal

```
python train.py --epochs 30 --batch 64 --lr 0.001
```

يبدأ التدريب من الصفر باستخدام Adam، ويختار CUDA تلقائيًا عند توفره في PyTorch. ينتج retrained.pt وretrain.csv دون تعديل best.pt أو history.csv. لاختيار النموذج الجديد احتفظ بنسخة من الملفين الأصليين ثم استبدلهما بالملفين الجديدين بنفس الاسمين الأصليين، وأعد فتح التطبيق والدفتر وأعد حساب النتائج. لا تختار دورة التدريب بناءً على درجات الاختبار.

Source https://github.com/haoyGONG/LPDGAN — Gong et al., IJCAI 2024.
Official archive https://drive.google.com/file/d/1ygdpsYdFVUbDoBtcTpb-D0ag9g-ONi0S/view
Keep the supplied sample.txt order. To recover missing images, place the official LPBlur.zip beside plate.py and rerun prepare(). Without the ZIP the recovery step attempts a verified download. Use the supplied subset for coursework and check the authors' terms before redistribution.
The assignment describes 10,288 pairs at 224×112. The downloaded archive contained 10,408 matching names. The selected 1,000 pairs were 350×150 before resizing. No labels or split files were included. labels.csv is a small unofficial manual transcription. Review ambiguous characters against the references. Each prediction covers only six Latin/digit slots. The OCR is experimental.

## نتائج النسخة المرفقة

تم اختيار الدورة 27 من 30. على 1000 زوج اختبار بلغ متوسط SSIM للشبكة 0.7010 و PSNR نحو 24.21 dB. تحسنت الخانات المقروءة من 23 إلى 72 من 222 على العينة اليدوية. تحقق تطابق كامل للخانات الست في حالة واحدة من 37. قد تنشئ الشبكة تفاصيل غير صحيحة، فلا تعتمد على الصورة الناتجة لإثبات هوية لوحة.
