"""Create the completed experiment report from verified logs and benchmark JSON.

Use the bundled document Python runtime, not the training environment.
"""
import hashlib
import json
from pathlib import Path
from statistics import mean
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

R=Path('/home/pc/mmseg_AI/research')
D=Path('/home/pc/mmseg_AI/data/data_row_v2_1')
E=R/'results/data_row_v2_1_completed_20261125'
O=R/'output/reports/data_row_v2_1_completed_20261125'
O.mkdir(parents=True,exist_ok=True)
A=json.loads((E/'experiment_results.json').read_text())
B=json.loads((E/'speed_benchmark.json').read_text())
S=json.loads((D/'stats.json').read_text())
models=['segformer_b0','deeplab_r34','agri_pidnet_s']
names={'segformer_b0':'SegFormer B0','deeplab_r34':'DeepLabv3+ R34','agri_pidnet_s':'Agri PIDNet S'}
short={'segformer_b0':'SegFormer','deeplab_r34':'DeepLab','agri_pidnet_s':'Agri PIDNet'}
benchmark={r['model']:r for r in B['results']}
records=A['records']; summary=A['summary']
classes=['background','Target corridor','Target crop row','Non target field']
labels=['Nền','Đường đi','Luống mục tiêu','Ruộng ngoài mục tiêu']

def f(x,n=2): return f'{x:.{n}f}'.replace('.',',')
def msd(x): return f"{f(x['mean'])} ± {f(x['sd'])}"
def si(m,key,split='test'): return msd(summary[m][split][key])

doc=Document(); sec=doc.sections[0]
sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.top_margin=sec.bottom_margin=Inches(.65)
sec.left_margin=sec.right_margin=Inches(.75)
for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Caption']:
    s=doc.styles[name];s.font.name='Liberation Serif';s.font.size=Pt(11.5);s.font.color.rgb=RGBColor(0,0,0)
    s.paragraph_format.space_after=Pt(6)
    for fonts in s.element.iter(qn('w:rFonts')):
        for attr in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:
            fonts.attrib.pop(qn('w:'+attr),None)
    for e in list(s.element.iter(qn('w:pBdr'))):e.getparent().remove(e)
doc.styles['Normal'].paragraph_format.line_spacing=1.06
doc.styles['Title'].font.size=Pt(22)
doc.styles['Subtitle'].font.size=Pt(13)
doc.styles['Heading 1'].font.size=Pt(16)
doc.styles['Heading 1'].paragraph_format.space_before=Pt(0)
doc.styles['Heading 2'].font.size=Pt(12.5)
doc.styles['Heading 2'].paragraph_format.space_before=Pt(8)
doc.styles['Caption'].font.size=Pt(10)
footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
doc.core_properties.title='Báo cáo tổng thể huấn luyện và đánh giá mô hình phân đoạn luống'
doc.core_properties.subject='data_row_v2_1, ba mô hình, ba seed, kết quả hoàn thành ngày 25/11/2026'

def p(t='',style=None): return doc.add_paragraph(t,style)
def h(t): return doc.add_heading(t,2)
def page(t):
    x=doc.add_heading(t,1);x.paragraph_format.page_break_before=True
def table(headers,rows,widths):
    assert abs(sum(widths)-7)<.02
    t=doc.add_table(rows=1,cols=len(headers));t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
    for col,w in zip(t.columns,widths):col.width=Inches(w)
    all_rows=[headers]+rows
    for i,vals in enumerate(all_rows):
        row=t.rows[0] if i==0 else t.add_row()
        pr=row._tr.get_or_add_trPr();pr.append(OxmlElement('w:cantSplit'))
        if i==0:pr.append(OxmlElement('w:tblHeader'))
        for j,(cell,txt,w) in enumerate(zip(row.cells,vals,widths)):
            cell.width=Inches(w);cell.text=str(txt);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cp=cell._tc.get_or_add_tcPr();shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E5EBF0' if i==0 else 'FFFFFF');cp.append(shade)
            mar=OxmlElement('w:tcMar')
            for side,v in [('top',75),('bottom',75),('left',80),('right',80)]:
                x=OxmlElement('w:'+side);x.set(qn('w:w'),str(v));x.set(qn('w:type'),'dxa');mar.append(x)
            cp.append(mar)
            for par in cell.paragraphs:
                par.paragraph_format.space_after=Pt(0);par.paragraph_format.line_spacing=1.0
                if j>0 and len(cell.text)<40:par.alignment=WD_ALIGN_PARAGRAPH.CENTER
                for run in par.runs:run.font.size=Pt(10.5);run.bold=i==0
    borders=OxmlElement('w:tblBorders')
    for side in ['top','left','bottom','right','insideH','insideV']:
        el=OxmlElement('w:'+side);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');el.set(qn('w:color'),'D9D9D9');borders.append(el)
    t._tbl.tblPr.append(borders)
    p().paragraph_format.space_after=Pt(0)
    return t

p('Báo cáo tổng thể huấn luyện và đánh giá mô hình phân đoạn luống','Title')
p('SegFormer B0   DeepLabv3+ ResNet 34   Agri PIDNet S','Subtitle')
p('Dữ liệu data_row_v2_1  |  Seed 42, 43 và 44  |  Hoàn thành ngày 25 tháng 11 năm 2026')
p('Chín lượt huấn luyện đã hoàn thành và được đánh giá bằng checkpoint tốt nhất trên validation của từng lượt. Trên 432 ảnh test nội bộ, SegFormer B0 có độ chính xác trung bình cao nhất và ít biến thiên giữa các seed. Agri PIDNet S suy luận nhanh nhất trong phép đo FP32 trên RTX 5060 Ti, nhưng độ chính xác thấp hơn rõ rệt. DeepLabv3+ ResNet 34 đứng thứ hai về mIoU toàn tập và tốt hơn SegFormer trên tập con test_new.')
h('1 Kết quả chính')
table(['Mô hình','mIoU %','mDice %','aAcc %'],[[names[m],si(m,'mIoU'),si(m,'mDice'),si(m,'aAcc')] for m in models],[1.90,1.70,1.70,1.70])
p('Các giá trị là trung bình ± độ lệch chuẩn mẫu của ba seed. Đây là biến thiên do các lượt huấn luyện trên một cách chia dữ liệu cố định, không phải khoảng tin cậy của khả năng tổng quát hóa sang vườn khác. Số liệu nguồn đã được log làm tròn đến hai chữ số thập phân.')
table(['Mô hình','Tham số triệu','Suy luận ảnh/s','Train giờ/seed'],[[names[m],f(benchmark[m]['parameters']/1e6,3),f(benchmark[m]['rgb_ram_to_mask_cpu']['fps']),msd(summary[m]['wall_hours'])] for m in models],[1.90,1.55,1.65,1.90])
p('Tốc độ ở bảng trên đo từ ảnh BGR đã giải mã trong RAM đến mask số nguyên trả về CPU; batch 1, FP32, resize đầu vào mạng 1280 × 720. Chưa bao gồm đọc file/video, hiển thị, lấy tim luống hoặc điều khiển xe. Mỗi mô hình dùng checkpoint seed42; giao thức chi tiết ở mục 8.')
h('Kết luận sử dụng')
p('Giữ SegFormer làm mô hình chính cho bài toán hiện hành; giữ DeepLab làm đối chứng CNN và Agri làm đối chứng tốc độ. Kết luận này dựa trên hệ thống cấu hình đang chạy, chưa tách riêng ảnh hưởng của kiến trúc, pretrained và loss. SegFormer còn lỗi biên và mảng dự đoán rời rạc, nên mIoU cao chưa đủ chứng minh khả năng dẫn đường an toàn.')
p('Báo cáo bao quát dữ liệu, thiết lập, checkpoint, độ chính xác, thời gian huấn luyện, tốc độ suy luận và giới hạn thực nghiệm. Không gộp kết quả lock1, lock2, 2anno hoặc các mô hình từ những đợt cũ vào bảng hiện tại.')

page('2 Dữ liệu và giao thức đánh giá')
table(['Tập','Số ảnh','Tỷ lệ %','Số nhóm'],[[s,S['counts'][s],f(100*S['counts'][s]/S['total']),S['groups'][s]] for s in ['train','val','test']]+[['Tổng',S['total'],'100,00',sum(S['groups'].values())]],[1.6,1.8,1.8,1.8])
p('Tất cả ảnh có kích thước 1920 × 1080. Nhóm thu được suy ra từ thời gian và số frame trong tên ảnh. Cách chia giữ nguyên nhóm lịch sử; các nhóm mới đã được phân bổ và khóa trước khi huấn luyện. Ba seed chỉ thay ngẫu nhiên của huấn luyện, không chia lại train/val/test. Nhóm suy ra từ tên file chưa đồng nghĩa độc lập hoàn toàn về vị trí vật lý trong ruộng.')
table(['ID','Nhãn','Phạm vi'],[
['0','background','Nền hợp lệ, có tham gia loss và metric.'],
['1','Target corridor','Hai rãnh sát luống mục tiêu dùng chung một lớp.'],
['2','Target crop row','Mặt luống mục tiêu gồm hai hàng cây và đất giữa chúng.'],
['3','Non target field','Phần ruộng không thuộc mục tiêu.'],
['255','ignore','Vùng bỏ qua, không phải lớp thứ năm.']],[.45,1.85,4.70])
h('Phân bố theo ngày')
table(['Ngày','Train','Val','Test'],[[f'{day[6:8]}/{day[4:6]}/{day[:4]}',v.get('train',0),v.get('val',0),v.get('test',0)] for day,v in sorted(S['dates'].items())],[2.2,1.6,1.6,1.6])
p('Test_old gồm 307 ảnh và test_new gồm 125 ảnh, là hai tập con của 432 ảnh test nội bộ. Chúng không phải hai vườn độc lập và không thể dùng chênh lệch giữa chúng để kết luận tác dụng của việc thêm dữ liệu huấn luyện.')
p('Theo chỉ báo sáng trung bình ảnh xám, test có 155 ảnh tối, 110 ảnh trung bình và 167 ảnh sáng; ngưỡng lần lượt là 90 và 150 trên thang 0–255. Đây không phải đo lux. Chưa có kết quả phân tầng đầy đủ theo ánh sáng, loại cây và giai đoạn sinh trưởng cho cả chín lượt trong báo cáo này.')
p('Metric chính cộng giao và hợp pixel trên toàn tập trước khi tính IoU từng lớp và lấy trung bình bốn lớp. Pixel 255 bị loại; background vẫn được tính. Validation chọn checkpoint; test chỉ dùng báo cáo. Test nội bộ đã được quan sát trong quá trình nghiên cứu, vì vậy cần một tập ngoài độc lập cho kết luận tổng quát hóa cuối cùng.')

page('3 Phần cứng và cấu hình mô hình')
table(['Thành phần','Cấu hình'],[
['GPU','NVIDIA GeForce RTX 5060 Ti, 16311 MiB VRAM; driver 580.178.04'],
['CPU và RAM','Intel Core Ultra 7 270K Plus, 24 CPU logic; RAM khoảng 30,81 GiB'],
['Hệ điều hành','Ubuntu 24.04.4 LTS, Linux 7.0.0-43-generic'],
['Môi trường','Python 3.11.16; PyTorch 2.7.1+cu128; CUDA runtime 12.8; cuDNN 9.7.1'],
['Framework','MMSegmentation 1.2.2; MMCV 2.1.0; MMEngine 0.10.7'],
['Thư viện ảnh','NumPy 1.26.4; OpenCV 4.11.0.86']],[1.75,5.25])
p('Thông số CUDA ở trên là runtime PyTorch, không phải dòng CUDA maximum version của nvidia-smi. Mã MMSeg local có chỉnh sửa metric và loss; vì vậy cần lưu phiên bản mã cùng config để tái lập, không chỉ ghi số phiên bản package.')
table(['Mô hình','Cấu trúc','Khởi tạo','Tham số'],[
['SegFormer B0','MiT B0 và đầu giải mã MLP','ImageNet','3.716.196'],
['DeepLabv3+ R34','ResNet 34, output stride 8, ASPP và nhánh phụ','ImageNet','25.359.544'],
['Agri PIDNet S','PIDNet S với CA-MKIR, SaE-D2T và BWR-Bag','Từ đầu','8.067.481']],[1.50,2.65,1.25,1.60])
p('Các số tham số được đếm trực tiếp từ mô hình bốn lớp đã nạp trên máy. DeepLab có 295.684 tham số thuộc auxiliary_head; tổng bảng bao gồm nhánh này dù nhánh phụ không chạy trong encode_decode. Không đồng nhất số tham số, dung lượng checkpoint có optimizer và bộ nhớ GPU khi chạy.')
h('Trọng số pretrained')
p('SegFormer nạp backbone từ mit_b0_20220624-7e0fe6dd.pth. DeepLab nạp backbone từ resnet34_8xb32_in1k_20210831-f257d4e6.pth với prefix backbone. Cả hai tệp nằm trong /home/pc/mmseg_AI/pretrained. Các đầu phân đoạn được học cho bộ nhãn bốn lớp hiện tại.')
p('Agri đặt pretrained=None và huấn luyện từ đầu trong đợt này. Kết quả thấp hơn không chứng minh riêng kiến trúc Agri kém hơn, vì điều kiện khởi tạo và hàm mất mát không đồng nhất với hai mô hình còn lại. Đây cũng không phải tái lập nguyên giao thức hay kết quả của bài báo Agri trên cotton.')
h('Hàm mất mát')
p('SegFormer: weighted Cross Entropy 1,0 và Masked Dice 0,5. DeepLab: cùng loss nhánh chính, thêm Cross Entropy nhánh phụ 0,4. Agri: Cross Entropy 0,40; Dice 0,25; Lovász 0,15; boundary loss 0,20, OHEM threshold 0,7 và min_kept 16.384, edge_width 4.')
p('Trọng số bốn lớp tính từ train: 1,29344295; 0,95498034; 0,89410318; 0,85747353. Không tính từ validation hoặc test.')

page('4 Thiết lập huấn luyện và dừng sớm')
table(['Thông số','Giá trị'],[
['Số lượt và seed','3 mô hình × 3 seed, gồm 42, 43, 44'],
['Batch train / val / test','2 / 1 / 1; một GPU, không tích lũy gradient'],
['Crop train','H × W = 512 × 1024'],
['Kích thước test','W × H = 1280 × 720, whole-image; khôi phục về ảnh gốc để chấm'],
['Optimizer','AdamW, betas 0,9 và 0,999; weight decay 0,01; clip L2 max_norm 1'],
['Kiểu tính toán train','AMP với loss scaling động'],
['Workers','Train 4; validation và test 2'],
['Một epoch tương đương','949 iteration; InfiniteSampler với shuffle'],
['Trần huấn luyện','75.920 iteration, tương đương 80 epoch'],
['Validation và warm-up','Mỗi 1.898 iteration; warm-up dài 1.898 iteration']],[2.35,4.65])
table(['Nhóm tham số','LR cơ sở','Warm-up factor'],[
['SegFormer backbone','0,00006','0,01'],
['SegFormer head','0,0006','0,01'],
['DeepLab','0,0001','0,01'],
['Agri PIDNet','0,0005','0,001']],[3.1,1.95,1.95])
p('PolyLR power 0,9 giảm learning rate về 0,000001 tại khoảng iteration 37.960, tương đương epoch 40; sau đó giữ LR thấp. SegFormer áp dụng head lr_mult 10 ở LR cơ sở, norm và pos_block không weight decay. Agri dùng AMP init_scale 512, growth_interval 2.000.')
h('Augmentation')
p('RandomResize giữ tỷ lệ ảnh, scale cơ sở 1920 × 1080 và ratio_range 0,75–1,10; RandomCrop với cat_max_ratio 0,90; lật ngang xác suất 0,5; xoay tối đa 3 độ xác suất 0,15, phần nhãn đệm là 255; PhotoMetricDistortion. Validation/test không sử dụng các phép tăng cường ngẫu nhiên và không test-time augmentation.')
h('Early stopping')
p('Theo dõi validation mIoU, min_delta 0,05 điểm phần trăm, patience 5. Chỉ đếm các lần không cải thiện sau iteration 37.960 và khi LR lớn nhất của mọi nhóm ≤ 1,01 × 10⁻⁶. Mốc tốt nhất được theo dõi từ đầu lượt train, không đặt lại khi chuyển sang pha LR thấp.')
p('Cả chín lượt dừng tại iteration 47.450, tức 50 epoch tương đương. Đây là mốc sớm nhất đạt năm lần validation đủ điều kiện mà không cải thiện đáng kể; không phải max_iters được đặt là 47.450. Checkpoint đem test là best_mIoU của toàn lượt, không phải checkpoint cuối.')
p('SegFormer và DeepLab bật deterministic=True; Agri dùng deterministic=False do các phép toán CUDA trong mạng tùy biến. Seed vẫn được đặt nhưng không cam kết tái tạo bit-identical cho Agri.')

page('5 Diễn biến hội tụ và chi phí huấn luyện')
table(['Mô hình','Seed','Best iter','Epoch','Val best %','Val cuối %','Giờ'],[[short[r['model']],r['seed'],r['best_iter'],f(r['best_epoch'],0),f(r['best_val']['mIoU']),f(r['last_val']['mIoU']),f(r['wall_hours'])] for r in records],[1.35,.5,.9,.6,1.25,1.25,1.15])
p('Thời gian mỗi lượt được tính từ timestamp thư mục log đến thông báo early stop, có bao gồm khởi tạo, validation và ghi checkpoint; chưa gồm ba lượt test sau train. Tổng chín lượt là '+f(sum(r['wall_hours'] for r in records))+' giờ. Thời gian này chịu ảnh hưởng tải máy tại thời điểm chạy, không phải benchmark huấn luyện cô lập.')
table(['Mô hình','Giờ/seed','Giây/iter train','Memory log MiB'],[[names[m],msd(summary[m]['wall_hours']),f(summary[m]['train_logged_mean_iter_s']['mean'],3),int(summary[m]['train_logged_max_memory_MiB']['mean'])] for m in models],[2.0,1.8,1.7,1.5])
p('Giây/iteration là trung bình các cửa sổ được logger ghi, không gồm toàn bộ chi phí giữa các iteration. Memory là giá trị lớn nhất quan sát trong các bản ghi train, không phải tổng VRAM của tiến trình theo nvidia-smi và không phải cam kết đỉnh bộ nhớ cho mọi đầu vào.')
h('Diễn giải hội tụ')
p('SegFormer đạt validation tốt nhất tại epoch 24–32 và giảm nhẹ ở cuối. DeepLab đạt tốt nhất tại epoch 26–38 nhưng validation cuối thấp hơn best từ 3,31 đến 5,99 điểm phần trăm. Agri đạt tốt nhất tại epoch 24–38, sau đó giảm từ 3,66 đến 5,81 điểm. Các số này củng cố việc dùng checkpoint validation-best; chúng không chứng minh chính xác nguyên nhân suy giảm là overfitting, BatchNorm hay learning rate nếu chưa làm đối chứng.')
p('Dừng cùng iteration phản ánh cùng chính sách patience sau pha LR thấp. Không thể từ đó kết luận cả ba kiến trúc đều cần đúng 50 epoch hoặc kéo dài train sẽ cải thiện. Ngân sách tối đa 80 epoch đã không được sử dụng hết ở cả chín lượt.')
h('Chọn một checkpoint để thử tiếp')
p('Nếu quy tắc chọn giữa ba seed là validation mIoU cao nhất, chọn SegFormer seed44 tại iter 28.470, DeepLab seed43 tại iter 28.470 và Agri seed43 tại iter 28.470. SegFormer seed42 có test cao hơn seed44 nhưng không nên chọn checkpoint chỉ vì nhìn thấy test. Báo cáo so sánh chính vẫn dùng đầy đủ ba seed, không chọn một lượt thuận lợi nhất.')

page('6 Độ chính xác trên toàn bộ tập test')
table(['Mô hình','Seed','mIoU %','mDice %','aAcc %'],[[short[r['model']],r['seed'],f(r['test']['metrics']['mIoU']),f(r['test']['metrics']['mDice']),f(r['test']['metrics']['aAcc'])] for r in records],[1.8,.6,1.55,1.55,1.5])
h('IoU từng lớp trung bình ba seed')
table(['Lớp','SegFormer','DeepLab','Agri PIDNet'],[[label]+[msd(summary[m]['test']['classes'][cl]['IoU']) for m in models] for cl,label in zip(classes,labels)],[1.9,1.7,1.7,1.7])
p('Đơn vị phần trăm; mỗi ô là trung bình ± SD. SegFormer cao hơn DeepLab 9,59 điểm phần trăm mIoU và cao hơn Agri 16,79 điểm. Riêng IoU đường đi, chênh lệch tương ứng là 3,73 và 10,00 điểm; riêng IoU luống là 2,56 và 7,81 điểm.')
p('Lợi thế mIoU tổng của SegFormer so với DeepLab còn đến nhiều từ background: chênh 25,22 điểm IoU. Vì mục tiêu ứng dụng là vị trí luống và hai rãnh, cần báo cáo cả IoU từng lớp, không chỉ một con số trung bình bốn lớp.')
h('Độ ổn định giữa các seed')
p('SD mIoU của SegFormer là 0,32 điểm, DeepLab 2,17 điểm và Agri 0,09 điểm. Agri ổn định ở mức độ chính xác thấp hơn; SD nhỏ không đồng nghĩa mô hình tốt hơn. Ba seed không đủ để coi là bằng chứng ý nghĩa thống kê của ưu thế kiến trúc. Chưa có bootstrap theo đơn vị thu hoặc khoảng tin cậy cho chênh lệch mô hình.')
p('aAcc là tỷ lệ pixel đúng, chịu ảnh hưởng diện tích lớp. mDice/F1 tính trung bình theo lớp; mFscore trong các log bằng mDice khi beta=1 nên không xem đây là hai bằng chứng độc lập. Không diễn giải aAcc 93,07% của SegFormer thành xác suất dẫn đường thành công 93,07%.')

page('7 Khác biệt giữa tập con và kiểu sai số')
table(['Mô hình','Test toàn bộ 432','Test old 307','Test new 125'],[[names[m],si(m,'mIoU'),si(m,'mIoU','test_old'),si(m,'mIoU','test_new')] for m in models],[1.9,1.7,1.7,1.7])
p('SegFormer có kết quả tương đối đồng đều giữa hai tập con: 86,08% và 86,92%. DeepLab tăng từ 72,55% ở test_old lên 88,62% ở test_new; Agri tăng từ 65,82% lên 80,26%. DeepLab tốt hơn SegFormer 1,70 điểm mIoU ở test_new, nên không kết luận SegFormer thắng ở mọi miền dữ liệu.')
p('mIoU toàn bộ được tính lại từ tổng pixel, không phải trung bình theo số ảnh của hai mIoU tập con. Test_old/test_new chỉ là phân nhóm nguồn trong cùng snapshot; không phải thí nghiệm trước và sau tăng dữ liệu. Để đo lợi ích thêm dữ liệu, cần giữ nguyên tập đánh giá và giao thức, so sánh các lượt train khác nhau một cách có kiểm soát.')
h('Precision và recall theo lớp')
table(['Lớp','SegFormer P / R','DeepLab P / R','Agri P / R'],[[label]+[f(summary[m]['test']['classes'][cl]['Precision']['mean'])+' / '+f(summary[m]['test']['classes'][cl]['Recall']['mean']) for m in models] for cl,label in zip(classes,labels)],[1.9,1.7,1.7,1.7])
p('P là precision, R là recall; bảng trình bày trung bình ba seed, đơn vị %. Background của DeepLab và Agri có recall cao nhưng precision thấp, phù hợp với hiện tượng dự đoán nền thừa trên các vùng không phải nền. Tuy vậy, chỉ từ P/R chưa xác định được pixel nền thừa chủ yếu đến từ lớp nào; cần confusion matrix để xác nhận.')
p('Luống của SegFormer có recall 97,39% và precision 93,77%: mô hình giữ được phần lớn luống thật nhưng vẫn có vùng nhận thừa. Với đường đi, IoU chỉ 81,47%, thấp hơn IoU luống 91,46%; đây là điểm cần ưu tiên khi mục tiêu là xác định hai rãnh và vị trí bánh xe.')
h('Giới hạn của nhận xét về ánh sáng')
p('Ảnh tối vẫn có trường hợp SegFormer dự đoán tốt và ảnh sáng vẫn có lỗi mảng rời. Chưa thể gán nguyên nhân sai số cho độ sáng chỉ bằng vài hình minh họa. Phân tích tiếp cần chấm cùng ảnh cho các mô hình, phân nhóm sáng/tối theo quy tắc cố định và kiểm soát ngày quay, giai đoạn cây, góc máy cùng nguồn video.')

page('8 Tốc độ suy luận và tài nguyên')
table(['Mô hình','Forward ms','Forward FPS','Pipeline ms','Pipeline FPS'],[[short[m],f(benchmark[m]['forward']['mean_ms']),f(benchmark[m]['forward']['fps']),f(benchmark[m]['rgb_ram_to_mask_cpu']['mean_ms']),f(benchmark[m]['rgb_ram_to_mask_cpu']['fps'])] for m in models],[1.6,1.35,1.35,1.35,1.35])
table(['Mô hình','Pipeline P50 ms','Pipeline P95 ms','Peak allocated MiB'],[[short[m],f(benchmark[m]['rgb_ram_to_mask_cpu']['p50_ms']),f(benchmark[m]['rgb_ram_to_mask_cpu']['p95_ms']),f(benchmark[m]['rgb_ram_to_mask_cpu']['peak_allocated_MiB'],1)] for m in models],[1.6,1.8,1.8,1.8])
h('Giao thức đo mới ngày 25 tháng 11 năm 2026')
p('Ba mô hình chạy tuần tự trên GPU RTX 5060 Ti, dùng checkpoint validation-best seed42 của mỗi mô hình. Batch 1, eval và inference_mode, FP32, tắt TF32 cho matmul và cuDNN, không autocast, không TensorRT hoặc torch.compile. CPU dùng 4 luồng, OpenCV 1 luồng, cuDNN benchmark=False. Dịch vụ desktop/remote vẫn dùng GPU; không có tác vụ huấn luyện đồng thời tại lúc kiểm tra.')
p('Mỗi chế độ có 10 lần warm-up, sau đó 3 vòng × 30 lần đo. Đồng bộ CUDA trước và sau mỗi lần, đo thời gian tường bằng perf_counter. FPS bằng 1000 chia độ trễ trung bình ms. P50/P95 tính trên 90 lần đo, không phải độ lệch chuẩn giữa ba seed. Danh sách ảnh và từng mẫu thời gian được lưu trong speed_benchmark.json.')
p('Forward dùng một tensor đã chuẩn hóa và nằm trên GPU, kích thước 1 × 3 × 720 × 1280; gọi encode_decode và nội suy logits về kích thước đầu vào. Pipeline luân phiên 10 ảnh test đầu danh sách đã giải mã trong RAM, chạy resize, đóng gói, chuẩn hóa, chuyển GPU, dự đoán, khôi phục kích thước gốc, argmax và đưa mask về CPU. Không đọc đĩa, không giải mã video, không ghi ảnh hoặc tính metric trong vùng đo.')
p('Peak allocated là đỉnh tensor memory PyTorch trong phép đo, không phải toàn bộ VRAM của CUDA context hoặc bộ nhớ reserved. Các tensor chuẩn bị benchmark vẫn tồn tại khi đo pipeline. Không dùng số này như yêu cầu bộ nhớ tối thiểu khi triển khai thực tế.')
h('Đánh đổi tốc độ và chất lượng')
p('Agri nhanh hơn SegFormer khoảng '+f(benchmark['agri_pidnet_s']['rgb_ram_to_mask_cpu']['fps']/benchmark['segformer_b0']['rgb_ram_to_mask_cpu']['fps'])+' lần ở pipeline FP32, nhưng thấp hơn 16,79 điểm mIoU. SegFormer có ít tham số nhất và nhanh hơn DeepLab khoảng '+f(benchmark['segformer_b0']['rgb_ram_to_mask_cpu']['fps']/benchmark['deeplab_r34']['rgb_ram_to_mask_cpu']['fps'])+' lần trong phép đo này. Ít tham số không tự động suy ra ít thời gian train hoặc ít bộ nhớ kích hoạt.')
p('Chưa báo cáo GFLOPs do chưa có phép đếm đã kiểm tra đầy đủ toán tử cho cả mạng tùy biến và attention. Chưa đo FP16, TensorRT, Jetson Nano, điện năng, độ trễ camera đến điều khiển hay FPS video toàn hệ thống. Không ngoại suy tốc độ desktop thành tốc độ trên thiết bị nhúng.')

page('9 Minh họa định tính trên cùng năm ảnh test')
seg42=next(r for r in records if r['model']=='segformer_b0' and r['seed']==42)
grid=Path(seg42['evaluation'])/'visual_5x3/contact_sheet_5x3.jpg'
p('SegFormer seed42. Cột trái: ảnh gốc; giữa: GT; phải: dự đoán. Xanh là luống, vàng là đường đi, đỏ là ruộng ngoài mục tiêu và đen là background. Năm ảnh lấy bằng sample seed42 cố định, không được chọn để đại diện đầy đủ mọi tình huống.')
doc.add_picture(str(grid),width=Inches(6.70))
p('Hình 1  Bảng ảnh gốc từ lượt test hiện hành. Chỉ số trên từng hàng là mIoU của riêng ảnh, không phải mIoU toàn tập.', 'Caption')

page('10 Phân tích định tính và giới hạn nghiên cứu')
p('Hình 1 cho thấy cấu trúc luống chính và hai rãnh thường được giữ liên tục, nhưng còn sai vị trí biên, lỗ nhỏ và các mảng xanh nhận nhầm ngoài luống. Ảnh 1 có đảo xanh ở ruộng bên trái; ảnh 2 có lỗ vàng trong luống; ảnh 5 có vùng nhận thừa phía dưới bên trái. Ảnh 4 tối nhưng dự đoán tương đối tốt. Biên GT có tính đa giác, nên cần kiểm tra overlay ảnh gốc trước khi quy toàn bộ sai khác nhỏ thành lỗi nhận thức của mô hình.')
h('Cẩn trọng với mIoU của riêng một ảnh')
p('Ảnh 3 của SegFormer42 có IoU đường đi 89,85%, luống 93,23%, ruộng ngoài 96,77%. GT không có background nhưng dự đoán có 774 pixel nền thừa, khiến background IoU=0 và mIoU bốn lớp còn 69,96%. DeepLab43 trên ảnh đó không dự đoán background nên background vắng ở cả GT và dự đoán, được loại khỏi trung bình, cho mIoU 92,87%. Chênh lệch tiêu đề này không có nghĩa hình học luống của SegFormer kém hơn 23 điểm.')
p('Ảnh 5 của SegFormer42 có mIoU 63,97%, vừa có lỗi phân đoạn thật vừa bị ảnh hưởng bởi lớp nền vắng trong GT. Agri42 trên cùng ảnh có IoU luống 94,52%, cao hơn SegFormer42 85,93%. Các trường hợp này cho thấy mô hình đứng đầu toàn tập không thắng trên từng ảnh. Không tự loại background khỏi metric chính để làm điểm đẹp hơn.')
h('Những kết luận chưa thể đưa ra')
p('Chưa có bằng chứng rằng mô hình tổng quát tốt sang vườn, loại cây hoặc hệ thống camera khác. Chia nhóm video giúp giảm trùng lặp gần nhưng cùng một ruộng vẫn có thể chia sẻ màu đất, góc nhìn và nền cảnh. Test nội bộ không thay thế đánh giá ngoài miền. Số ảnh test cũng không bằng số quan sát độc lập về mặt thống kê.')
p('Chưa có nhãn xác nhận từng ảnh theo loại cây và giai đoạn phát triển, confusion matrix tổng, đánh giá biên, sai số tim, tỷ lệ chọn nhầm luống, mất luống, báo luống giả khi hết luống hoặc độ ổn định theo thời gian. Vì vậy chưa kết luận được chất lượng dẫn đường hoặc an toàn vận hành từ các metric phân đoạn.')
h('Các thực nghiệm nên thực hiện tiếp')
p('Ưu tiên khóa một tập test ngoài vườn và báo cáo theo phiên thu; giữ riêng validation để điều chỉnh hậu xử lý hoặc augmentation. Đánh giá tim luống bằng điểm tham chiếu độc lập, chuẩn hóa sai số theo bề rộng luống thật và tính cả lỗi bỏ sót. Báo chênh lệch mô hình cùng khoảng tin cậy bằng lấy mẫu lại theo đơn vị thu, đồng thời tách biến thiên giữa seed.')
p('Nếu nghiên cứu nguyên nhân Agri thấp hơn, cần thí nghiệm đối chứng pretrained hoặc điều kiện khởi tạo tương đương, rồi thay từng yếu tố loss và lịch học trên validation. Nếu nghiên cứu tăng dữ liệu/augmentation, giữ nguyên test, ngân sách và seed, chỉ thay yếu tố cần đo. Không tiếp tục chọn cấu hình dựa trên những ảnh test đã xem.')
p('Để triển khai trên xe, đo riêng chuỗi camera → tiền xử lý → mô hình → lấy đường → điều khiển trên đúng phần cứng. Kiểm tra FP16 hoặc TensorRT phải đi kèm đánh giá lại độ chính xác; không coi tốc độ cao hơn là cải thiện nếu làm tăng lỗi chọn nhầm luống.')

page('11 Nguồn số liệu và tái lập báo cáo')
p('Thư mục gốc nghiên cứu: /home/pc/mmseg_AI/research. Các đường dẫn ngắn trong bảng dưới được tính từ thư mục này. Kết quả thuộc duy nhất phiên bản data_row_v2_1 và không ghi đè các log, checkpoint hoặc báo cáo phương pháp trước đó.')
table(['Nội dung','Đường dẫn hoặc quy ước'],[
['Dữ liệu khóa','/home/pc/mmseg_AI/data/data_row_v2_1'],
['Config','configs/data_row_v2_1/'],
['Lệnh train và test','DATA_ROW_V2_1_3SEEDS_COMMANDS.md'],
['Gốc từng lượt','work_dirs/data_row_v2_1/{model}/seed{seed}/'],
['Checkpoint chấm','best_mIoU_iter_{best_iter}.pth, theo bảng mục 5'],
['Kết quả từng lượt','evaluation/{timestamp}/test, test_old, test_new'],
['Ảnh minh họa','evaluation/{timestamp}/visual_5x3/'],
['Số liệu tổng hợp','results/data_row_v2_1_completed_20261125/experiment_results.json'],
['Benchmark tốc độ','results/data_row_v2_1_completed_20261125/speed_benchmark.json'],
['Mã thu thập và báo cáo','scripts/collect_completed_v2_1.py; scripts/benchmark_completed_v2_1.py; scripts/create_completed_v2_1_report.py']],[1.75,5.25])
table(['Model folder','Seed','Evaluation timestamp'],[[r['model'],r['seed'],Path(r['evaluation']).name] for r in records],[3.1,.7,3.2])
p('Các tệp JSON tổng hợp chứa đường dẫn tuyệt đối tới log, config, checkpoint và metric nguồn. Model folder lần lượt là segformer_b0, deeplab_r34 và agri_pidnet_s. Config DeepLab dùng tiền tố deeplabv3plus_r34; hai mô hình còn lại dùng đúng model folder, tiếp theo là _4class_seed{seed}.py.')
p('Để thu thập lại số liệu, dùng Python trong /home/pc/mmseg_AI/env/bin/python chạy collect_completed_v2_1.py. Đo tốc độ bằng cùng Python với env -u LD_LIBRARY_PATH và benchmark_completed_v2_1.py khi GPU không chạy train. Bộ tạo Word sử dụng môi trường tài liệu, tách riêng khỏi môi trường huấn luyện.')
p('Báo cáo đã đối chiếu đủ 9 lượt test đầy đủ 432 ảnh, 9 test_old và 9 test_new, cùng 9 bảng 5×3. Mean/SD tổng hợp từ log đã làm tròn; số liệu precision/recall từng lớp cũng là số đã log. Dấu vân tay tệp nguồn được lưu trong source_hashes.json để truy vết phiên bản.')

dest=O/'Bao_cao_hoan_thanh_huan_luyen_data_row_v2_1.docx'
doc.save(dest)
paths={D/'stats.json',D/'manifest.json',E/'experiment_results.json',E/'speed_benchmark.json',
       R/'configs/data_row_v2_1/common.py',R/'hooks/low_lr_early_stopping_hook.py',
       Path(__file__),R/'scripts/collect_completed_v2_1.py',R/'scripts/benchmark_completed_v2_1.py',
       R.parent/'repo/mmseg/evaluation/metrics/iou_metric.py'}
for r in records:
    paths.update([Path(r['config']),Path(r['train_log']),Path(r['scalar_file'])])
    paths.update(Path(r[s]['source']) for s in ['test','test_old','test_new'])
hashes={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in sorted(paths)}
(E/'source_hashes.json').write_text(json.dumps(hashes,indent=2,ensure_ascii=False)+'\n')
print(dest)
