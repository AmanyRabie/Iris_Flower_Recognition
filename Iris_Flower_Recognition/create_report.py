from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.units import cm

out='project_report.pdf'
doc=SimpleDocTemplate(out,pagesize=A4,rightMargin=1.6*cm,leftMargin=1.6*cm,topMargin=1.4*cm,bottomMargin=1.4*cm)
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='MainTitle', parent=styles['Title'], alignment=TA_CENTER, fontSize=19, leading=23, spaceAfter=10))
styles.add(ParagraphStyle(name='Sub', parent=styles['Normal'], alignment=TA_CENTER, fontSize=9, leading=12))
styles.add(ParagraphStyle(name='Small', parent=styles['BodyText'], fontSize=8.5, leading=11))
styles.add(ParagraphStyle(name='H2x', parent=styles['Heading2'], fontSize=12, leading=15, spaceBefore=7, spaceAfter=4))
P=lambda t,st='BodyText': Paragraph(t,styles[st])
story=[]
story += [P('Iris Flower Recognition System','MainTitle'),P('Pattern Recognition Course | Teaching Assistant: Dr. Al-Zhraa Ahmed | Supervisor: Dr. Mina Younan','Sub'),Spacer(1,10)]
story += [P('1. Project Overview','H2x'),P('This project builds a machine-learning system that predicts an Iris species from four numeric flower measurements: sepal length, sepal width, petal length, and petal width. It also explores unsupervised grouping using K-Means. The project uses the Fisher Iris dataset provided by Scikit-learn, with 150 original records and three classes: setosa, versicolor, and virginica.','Small')]
story += [P('2. Dataset Preparation','H2x'),P('The dataset was inspected for missing values and duplicate rows. One duplicate row was identified and removed, leaving 149 records. The data was split into training and testing sets using an 80/20 stratified split (119 training records and 30 test records). StandardScaler is included inside Scikit-learn Pipelines to prevent information from the test folds leaking into preprocessing.','Small')]
story += [P('3. Methods','H2x'),P('<b>Classification:</b> K-Nearest Neighbors (KNN) and Support Vector Machine (SVM) are the required classifiers. Random Forest is included as an additional comparison model. GridSearchCV tunes their hyperparameters. Nested five-fold cross-validation estimates the model-selection process on the training data. The held-out test set is reserved for final evaluation.','Small'),P('<b>Clustering:</b> K-Means forms three groups without using species labels during fitting. Silhouette Score measures cluster separation; Adjusted Rand Index (ARI) compares the resulting clusters with known labels only after clustering. PCA projects the measurements into two dimensions for visualization.','Small')]
story += [PageBreak(),P('4. Classification Results','H2x'),P('Results from the final reproducible run. Precision, Recall, and F1 are macro averages.','Small')]
data=[['Model','Test Accuracy','Precision','Recall','F1','Nested CV'],['KNN','1.0000','1.0000','1.0000','1.0000','0.9572'],['SVM','0.9333','0.9333','0.9333','0.9333','0.9659'],['Random Forest','0.9333','0.9333','0.9333','0.9333','0.9319']]
t=Table(data,colWidths=[3.2*cm,2.5*cm,2.3*cm,2.3*cm,2.3*cm,2.6*cm],repeatRows=1)
t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8eaf6')),('GRID',(0,0),(-1,-1),0.5,colors.grey),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),8),('ALIGN',(1,1),(-1,-1),'CENTER'),('PADDING',(0,0),(-1,-1),6)]))
story += [t,Spacer(1,8),P('The recommended model is <b>SVM</b>, because it achieved the highest mean nested cross-validation accuracy (0.9659). KNN achieved 1.0000 test accuracy on this particular 30-record test split. These results should not be interpreted as a guarantee of performance on other datasets.','Small')]
story += [P('5. Clustering and Bonus Features','H2x'),P('K-Means achieved a Silhouette Score of 0.4607 and an Adjusted Rand Index of 0.6303. Implemented bonus features include hyperparameter optimization, PCA visualization, permutation feature importance, automatic model recommendation, batch CSV prediction, and downloadable prediction results.','Small')]
story += [P('6. Interactive Application','H2x'),P('The Streamlit dashboard provides single-record prediction, batch CSV prediction and export, model evaluation tables and charts, and K-Means clustering results. Run <b>python main.py</b> first to train and save the model bundle, then run <b>streamlit run app.py</b>.','Small')]
story += [PageBreak(),P('7. Team Members and Proposed Work Distribution','H2x')]
team=[['#','Team member','Proposed responsibility'],['1','Amany Rabie Gomaa','Dataset research and cleaning checks'],['2','Kholoud Shaban Kamel','Coordination, preprocessing and documentation review'],['3','Ali Khaled Khairy','KNN implementation and tuning'],['4','Abdullah Adel Ahmed','SVM implementation and tuning'],['5','Abdelmalek Moataz Abdelhamid','Random Forest and classification evaluation'],['6','Emad Eldein Mohamed Abdelhalim','K-Means and clustering evaluation'],['7','Ammar Mohamed Abdelhakim','PCA and feature-importance analysis'],['8','Ali Ahmed Ali','Streamlit single and batch prediction'],['9','Abdulrahman Alaa Ashour','Testing, report, README and packaging']]
t2=Table(team,colWidths=[0.8*cm,6.1*cm,10.4*cm],repeatRows=1)
t2.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8eaf6')),('GRID',(0,0),(-1,-1),0.4,colors.grey),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),7.5),('VALIGN',(0,0),(-1,-1),'TOP'),('PADDING',(0,0),(-1,-1),4)]))
story += [t2,Spacer(1,7),P('<b>Important:</b> The contribution assignments above are proposed placeholders. The team must confirm and edit them to reflect the work each member actually completed before submission.','Small')]
story += [P('8. Dataset Source and Limitations','H2x'),P('Dataset source: Scikit-learn Fisher Iris dataset documentation: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html','Small'),P('This project classifies flowers from numeric measurements; it does not classify uploaded flower photographs. Iris is a small educational dataset, so its results do not establish performance on real-world flower images or other populations.','Small')]
story += [P('9. Final Submission Items to Complete','H2x'),P('Before submission, the team should upload the source files to its GitHub repository and add the real repository URL to the README. Run the Streamlit dashboard and capture genuine screenshots. Confirm the contribution record, complete the required APMAS registration/progress updates, and verify the project on a clean environment. A GitHub URL and dashboard screenshots have not been supplied/included in this package.','Small')]
doc.build(story)
