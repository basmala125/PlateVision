"""PlateVision desktop browser. Run with python gui.py."""
import sys, random
from pathlib import Path
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap, QColor
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QLabel,QPushButton,
 QGridLayout,QHBoxLayout,QVBoxLayout,QFileDialog,QComboBox,QTabWidget,
 QTableWidget,QTableWidgetItem,QHeaderView,QMessageBox,QProgressBar,QAbstractItemView)
import plate as p

class Evaluation(QThread):
    progress=Signal(int)
    error=Signal(str)
    def run(self):
        try:
            p.evaluate(self.progress.emit)
        except Exception as exc:
            self.error.emit(str(exc))

def picture(a):
    a=p.np.ascontiguousarray(a)
    h,w=a.shape
    return QPixmap.fromImage(QImage(a.data,w,h,w,QImage.Format.Format_Grayscale8).copy())

def button(title,callback):
    b=QPushButton(title)
    b.clicked.connect(callback)
    return b

def table():
    t=QTableWidget()
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.verticalHeader().hide()
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    t.setAlternatingRowColors(True)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    return t

def populate(t,headers,rows):
    t.setColumnCount(len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.setRowCount(len(rows))
    for i,row in enumerate(rows):
        t.setRowHeight(i,38)
        for j,v in enumerate(row):
            val=QTableWidgetItem(str(v))
            val.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if j==0:val.setForeground(QColor('#00776d'))
            t.setItem(i,j,val)

class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('PlateVision  |  Image Processing Lab')
        self.resize(1250,690)
        self.worker=None
        self.labels=p.pd.read_csv(p.BASE/'labels.csv').set_index('file').text.to_dict()
        root=QWidget()
        self.setCentralWidget(root)
        layout=QVBoxLayout(root)
        layout.setContentsMargins(20,14,20,14)
        layout.setSpacing(10)
        top=QHBoxLayout()
        top.addWidget(QLabel('<span style="font-size:25px;color:#08796e"><b>PlateVision</b></span>　 /　 LPBlur lab'))
        top.addStretch()
        top.addWidget(QLabel('1,000 pairs    •    7 filters + Residual U-Net    •    Grayscale'))
        layout.addLayout(top)
        bar=QHBoxLayout()
        self.pick=QComboBox()
        self.pick.setEditable(True)
        self.pick.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.pick.addItems(p.FILES)
        self.pick.completer().setFilterMode(Qt.MatchFlag.MatchContains)
        self.pick.activated.connect(self.load)
        bar.addWidget(self.pick,1)
        for name,fn in [('Previous',lambda:self.step(-1)),('Next',lambda:self.step(1)),
                        ('Random',lambda:self.load(random.randrange(len(p.FILES)))),
                        ('Open image',self.open_file),('Save PNG',self.save)]:
            bar.addWidget(button(name,fn))
        layout.addLayout(bar)
        self.tabs=QTabWidget()
        layout.addWidget(self.tabs,1)
        view=QWidget()
        self.tabs.addTab(view,'01   Compare images')
        grid=QGridLayout(view)
        self.cards=[]
        for i in range(10):
            box=QWidget()
            box.setObjectName('card')
            v=QVBoxLayout(box)
            v.setSpacing(2)
            title,img,detail=QLabel(),QLabel(),QLabel()
            img.setAlignment(Qt.AlignmentFlag.AlignCenter)
            img.setMinimumSize(100,55)
            img.setScaledContents(False)
            img.setSizePolicy(img.sizePolicy().Policy.Ignored,img.sizePolicy().Policy.Ignored)
            title.setStyleSheet('font-weight:bold;color:#007367')
            detail.setStyleSheet('font: 12px Consolas, monospace')
            v.addWidget(title)
            v.addWidget(img,1)
            v.addWidget(detail)
            grid.addWidget(box,i//5,i%5)
            self.cards.append((title,img,detail))
        self.details=table()
        self.tabs.addTab(self.details,'02   Image metrics & OCR')
        summary=QWidget()
        self.tabs.addTab(summary,'03   Dataset results')
        v=QVBoxLayout(summary)
        v.addWidget(QLabel('<b>LPBlur averages</b>    /    1,000 pairs for image quality • 37 annotated plates for OCR'))
        self.totals=table()
        v.addWidget(self.totals)
        v.addWidget(QLabel('Higher PSNR and SSIM are better. Lower MSE is better. Exact match covers six slots only.'))
        self.runbutton=button('Recalculate all 1,000 pairs',self.start)
        v.addWidget(self.runbutton)
        self.progress=QProgressBar()
        self.progress.setRange(0,len(p.FILES))
        v.addWidget(self.progress)
        self.note=QLabel()
        layout.addWidget(self.note)
        self.method=QComboBox()
        self.method.addItems(['All images','Input','HE','CLAHE','Gamma','Unsharp','Wiener','Gaussian','Median','Residual U-Net'])
        bar.insertWidget(bar.count()-1,self.method)
        self.load(0)
        self.summary()

    def step(self,d):
        self.load((self.idx+d)%len(p.FILES))

    def load(self,i):
        if i<0:return
        self.idx=i
        self.pick.setCurrentIndex(i)
        name=p.FILES[i]
        self.render(name,*p.read_pair(name))

    def open_file(self):
        f,_=QFileDialog.getOpenFileName(self,'Open cropped plate','','Images (*.png *.jpg *.jpeg *.bmp *.webp)')
        if f:
            try:
                a=p.cv.imdecode(p.np.fromfile(f,p.np.uint8),p.cv.IMREAD_COLOR)
                x=p.cv.resize(p.cv.cvtColor(a,p.cv.COLOR_BGR2GRAY),(224,112),interpolation=p.cv.INTER_AREA)
                self.pick.setCurrentIndex(-1)
                self.pick.setEditText(Path(f).name)
                self.render(Path(f).name,x,None)
                self.tabs.setCurrentIndex(0)
            except Exception as exc:QMessageBox.warning(self,'Image error',str(exc))

    def render(self,name,x,ref):
        self.name=name
        truth=self.labels.get(name) if ref is not None else None
        self.images=p.enhance(x)
        rows=[]
        self.pix=[]
        for i,(key,y) in enumerate(self.images.items()):
            pred=p.ocr(y)
            metrics=p.quality(y,ref) if ref is not None else {}
            values=[format(metrics[k],'.4f') if metrics else '—' for k in ('PSNR','SSIM','MSE')]
            correct=str(sum(a==b for a,b in zip(pred,truth)))+'/6' if truth else '—'
            rows.append([key,*values,pred,truth or '—',correct])
            title,img,detail=self.cards[i]
            title.setText(key)
            detail.setText('OCR   '+pred+'   SSIM '+values[1])
            self.pix.append(picture(y))
        title,img,detail=self.cards[9]
        title.setText('Sharp reference')
        detail.setText('Manual text   '+(truth or '—'))
        img.clear()
        if ref is None:
            img.setText('No paired reference')
        else:
            self.pix.append(picture(ref))
            self.images['Sharp reference']=ref
        self.note.setText((f'{self.idx+1} / 1000    •    ' if ref is not None else 'External crop    •    ')+name+'    |    OCR reads six slots after the province symbol. ? = uncertain')
        populate(self.details,['Method','PSNR (dB)','SSIM','MSE','OCR','Manual','Correct'],rows)
        self.fit()

    def fit(self):
        for pix,(_,img,_) in zip(getattr(self,'pix',[]),self.cards):
            img.setPixmap(pix.scaled(img.size(),Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self.fit()

    def showEvent(self,event):
        super().showEvent(event)
        self.fit()

    def save(self):
        key=self.method.currentText()
        f,_=QFileDialog.getSaveFileName(self,'Save PNG',Path(self.name).stem+'_'+key+'.png','PNG (*.png)')
        if f:
            try:
                data=self.images.copy()
                if len(data)==9:data['No reference']=p.np.zeros_like(data['Input'])
                y=p.panel(data) if key=='All images' else data[key]
                p.cv.imencode('.png',y)[1].tofile(str(Path(f).with_suffix('.png')))
            except Exception as exc:QMessageBox.warning(self,'Save failed',str(exc))

    def summary(self):
        path=p.OUT/'summary.csv'
        if path.exists():
            df=p.pd.read_csv(path)
            keys=['PSNR','SSIM','MSE','character_pct','exact_pct']
            populate(self.totals,['Method','PSNR','SSIM','MSE','Slots %','Exact %'],
                     [[r.method]+[format(r[k],'.4f') for k in keys] for _,r in df.iterrows()])

    def start(self):
        self.worker=Evaluation(self)
        self.progress.setValue(0)
        self.worker.progress.connect(self.progress.setValue)
        self.worker.error.connect(lambda msg:QMessageBox.warning(self,'Evaluation failed',msg))
        self.worker.finished.connect(self.done)
        self.runbutton.setEnabled(False)
        self.worker.start()

    def done(self):
        self.summary()
        self.runbutton.setEnabled(True)

    def closeEvent(self,event):
        if self.worker and self.worker.isRunning():
            event.ignore()
            QMessageBox.information(self,'Evaluation','Please wait for the evaluation to finish.')
        else:super().closeEvent(event)

def app():
    a=QApplication(sys.argv)
    a.setStyle('Fusion')
    a.setStyleSheet("""
    QWidget {color:#17364b;background:#eef3f6;font:14px 'Segoe UI',sans-serif}
    QWidget#card,QWidget#card QLabel,QTableWidget,QComboBox,QLineEdit {background:white}
    QWidget#card {border-radius:9px}
    QPushButton,QComboBox,QTabBar::tab {padding:8px 13px;border:none;border-radius:5px;background:white}
    QPushButton:hover,QTabBar::tab:selected {background:#08796e;color:white}
    QPushButton:disabled {color:#82949a}
    QTabWidget::pane,QTableWidget {border:none}
    QTableWidget {alternate-background-color:#f2f8f7;gridline-color:#dfe9ec}
    QHeaderView::section {color:white;background:#17364b;padding:10px;border:none}
    QProgressBar::chunk {background:#08796e}
    """)
    return a

if __name__=='__main__':
    a=app()
    p.prepare()
    w=Window()
    w.show()
    sys.exit(a.exec())
