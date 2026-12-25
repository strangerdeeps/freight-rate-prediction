import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, Image, Spacer, CondPageBreak
s=getSampleStyleSheet(); P=lambda t,k="BodyText":Paragraph(t,s[k]); story=[P("Freight Rate Prediction: Validation Report","Title")]
def h(t): story.append(P(t,"Heading2"))
def b(items): story.extend(P("• "+i) for i in items)
h("Data findings"); b([
"48,000 labeled loads (Jan–Oct 2025); 12,000 to predict (Nov–Dec 2025). The task is a forecast into the future.",
"Rate per mile falls as distance grows. Reefer is priced above Flatbed, and Flatbed above Dry Van.",
"Missing weight (300 train, 165 final) and market_index (374, 249); negative weights (292, 145).",
"About 1.4% of training labels sit far from a robust fit, in both directions, with a clear gap from normal rows.",
"The final set has 8 cities that never appear in training.",
"quote_signal tracks rate per mile closely in some months, inversely in others, and not at all in August. Its link to distance in Nov and Dec is near zero, like August, so I dropped it. Keeping it could look strong on some splits and then fail on the final data."])
h("Cleaning and features"); b([
"Negative weight: absolute value. Missing weight: constant plus a flag. Missing market_index: that day’s median.",
"I removed bad prices from the training rows of each fold only. Test rows are never removed.",
"I used coordinates instead of city names. Time features: trend, position in quarter, row and daily market index."])
h("Model"); story.append(P("Target is log(rate per mile). Ridge regression handles the smooth and time effects, which it can extend into unseen months; gradient-boosted trees fit the remaining non-linear load effects, without time features."))
h("Split and validation"); story.append(P("A random split would let the model see the same days it is tested on, so I trained on past months and tested on the next two. The baseline is median rate per mile by equipment."))
r=pd.read_csv("validation_results.csv"); rows=[[P(str(v)) for v in r.columns]]+[[P(str(v)) for v in x] for x in r.values]
story+= [Spacer(1,6),Table(rows,colWidths=[105,105,55,50,45,55],style=[("GRID",(0,0),(-1,-1),.4,colors.grey),("VALIGN",(0,0),(-1,-1),"TOP")])]
story.append(P("MAE is in dollars; MAPE and MedAPE are percentages. Test metrics include the suspicious labels, so MAPE is well above MedAPE. I chose the features and model using these tests, so expect final error to be somewhat higher."))
story.append(CondPageBreak(300)); h("December chart (produced by score.py)"); story.append(Image("scorer_results/candidate_december.png",width=480,height=480*0.46,kind="proportional"))
h("Limitations"); b([
"November and December have no labeled history, so holiday and year-end effects cannot be learned or checked.",
"The chart uses market_index taken as the daily median of the unlabeled final-set features; coordinates come from training data."])
SimpleDocTemplate("report.pdf",pagesize=A4,leftMargin=45,rightMargin=45,topMargin=40,bottomMargin=40).build(story)
