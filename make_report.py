import json
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image
M=json.load(open('metrics.json'));R=M['results'];ss=getSampleStyleSheet();P=lambda t,s='BodyText':Paragraph(t,ss[s])
def T(rows,w=None):
    t=Table(rows,colWidths=w);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#5b5fd6')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('GRID',(0,0),(-1,-1),.4,colors.grey),('FONTSIZE',(0,0),(-1,-1),9)]));return t
rows=[['Model','Accuracy','Precision','Recall','F1','ROC-AUC']]+[[k]+[f"{v[m]:.3f}" for m in['accuracy','precision','recall','f1','roc_auc']] for k,v in R.items()]
b=M['best'];c=R[b]['confusion']
E=[P('Customer Churn Prediction: ML Report','Title'),P('Data: customer_churn_model_v2.csv (synthetic, 800 customers, 41.8% churn). Code: churn_model.py (seed 42, fully reproducible).'),
P('1. Preprocessing','Heading2'),P('No missing values or duplicates. CustomerID dropped (identifier). Five categorical features (Region, SubscriptionType, ContractType, PaymentMethod, AutoPay) were One-Hot encoded (drop-first); seven numeric features (Age, TenureMonths, MonthlyChargesINR, TotalChargesINR, SupportTickets, LatePayments) were MinMax scaled. Encoders and scalers sit inside a scikit-learn Pipeline and are fitted on training data only, so nothing leaks from the test set.'),
P('2. Split','Heading2'),P(f"Stratified 80/20 split: {M['n_train']} train / {M['n_test']} test, preserving the churn rate in both."),
P('3. Models','Heading2'),P('Logistic Regression (max_iter=1000) and Random Forest (300 trees, min_samples_leaf=5). Default threshold 0.5.'),
P('4. Evaluation (test set)','Heading2'),T(rows),Spacer(1,6),Image('roc_curve.png',width=300,height=240),
P(f"Selected model: <b>{b}</b> (highest ROC-AUC, and simpler to explain). Confusion matrix: TN={c[0][0]}, FP={c[0][1]}, FN={c[1][0]}, TP={c[1][1]}."),
P('Top drivers (standardised effect on churn, Logistic Regression)','Heading3'),T([['Feature','Coefficient','Direction']]+[[n.split('__')[1],f"{v:+.2f}",'raises churn risk' if v>0 else 'lowers churn risk'] for n,v in M['top']],[200,80,150]),
P('5. Risk scores','Heading2'),P('churn_risk_scores.csv lists every customer with a churn probability (ChurnRiskScore), a Low/Medium/High band (cut-offs 0.33 / 0.66), the predicted and actual label, and a Split column. Only rows marked "test" are unseen by the model; "train" rows are in-sample and should not be used to judge accuracy.'),
P('6. Interpretation and limits','Heading2'),P('Performance is modest (ROC-AUC about 0.68, recall about 0.51): the model ranks customers better than chance but would miss roughly half of churners at a 0.5 cut-off. Customers on One-Year or Two-Year contracts churn markedly less, while late payments and support tickets raise risk, so retention effort is best aimed at month-to-month customers with late payments. The two models perform about equally, which suggests the signal in this synthetic dataset is limited rather than the model being too simple. Lowering the threshold would raise recall at the cost of precision. With only 160 test customers, differences between models are within noise. Data is synthetic, for learning purposes.')]
SimpleDocTemplate('churn_report.pdf',pagesize=A4,topMargin=40,bottomMargin=40).build(E)
