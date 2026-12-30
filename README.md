# چلانے کا طریقہ (Google Colab یا اپنا کمپیوٹر)
1. `GeneratedLabelledFlows.zip` کو extract کر کے `data` فولڈر میں رکھیں۔
2. `pip install -r requirements.txt`
3. `python train.py --data data`  (Colab میں GPU آن کریں۔ کم RAM ہو تو `--max-rows 300000`)
4. `streamlit run app.py`

Colab میں ایپ براہِ راست براؤزر میں نہیں کھلتی۔ `artifacts` فولڈر ڈاؤن لوڈ کر کے ایپ اپنے کمپیوٹر پر چلائیں۔

## رپورٹ اور viva کے لیے ایمانداری سے بتائیں
- Split دس منٹ کے time blocks پر random ہے، اس لیے ایک ہی حملے کے حصے train اور test دونوں میں آ سکتے ہیں۔ نتائج حقیقی دنیا سے بہتر دکھ سکتے ہیں۔
- IP فیچر نہیں ہے، لیکن graph کی ساخت سے ماڈل حملہ آور مشین کو پہچان سکتا ہے۔
- Graph پورے دس منٹ کو دیکھتا ہے، یعنی یہ offline تجزیہ ہے۔
- Autoencoder اور Isolation Forest صرف normal ٹریفک سے سیکھتے ہیں (zero-day والا زاویہ)۔
