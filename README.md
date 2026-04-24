# ACC102 Track4 - Investment Decision Support System

## Research Question
**Which companies offer the best balance between profitability, valuation, and risk?**  
This tool supports retail investors, beginner financial analysts, and portfolio decision-makers in identifying financially strong, fairly valued, and low-risk companies through data-driven analysis. It helps users make more informed decisions when evaluating tech stocks, based on historical data and predictive insights.

## Target Users
- **Retail Investors**: Individuals who rely on objective financial metrics to make informed buy, hold, or sell decisions for technology stocks.
- **Beginner Financial Analysts**: Entry-level analysts who need an intuitive tool to interpret financial indicators, compare performance, and understand corporate health.
- **Portfolio Decision-Makers**: Professionals who require efficient comparison, forecasting, and ranking functions to support portfolio strategy and allocation.

## Data Source
The data is obtained from **WRDS (Wharton Research Data Services)**, which provides comprehensive financial data for major listed technology companies. Metrics include revenue, net income, return on equity (ROE), profit margin, debt ratio, earnings per share (EPS), and price-to-earnings (P/E) ratio. The data was collected on **April 23, 2026**, and has been cleaned and preprocessed to ensure accuracy for analysis.

## Features
- **Company Financial Dashboard**:  
  Interactive interface that displays key financial indicators clearly and supports cross-company and cross-year comparisons. Users can assess the financial health of a company at a glance and track its performance over time, allowing them to make more informed decisions.

- **Key Metrics & Trend Analysis**:  
  Visual trend charts for revenue, ROE, profit margin, debt ratio, and other indicators to identify growth patterns, stability, and potential risks. Users can easily spot trends and anticipate future performance based on historical data, assisting them in long-term planning.

- **Peer Comparison**:  
  Allows users to compare the selected company with industry peers using synchronized charts. This feature highlights strengths and vulnerabilities, providing a clearer picture of a company’s performance relative to competitors, and aids in benchmarking against the industry.

- **ML Prediction for Revenue Growth**:  
  Machine learning models (Random Forest & Linear Regression) trained on historical financial data to forecast revenue growth for future planning and investment forecasting. The predictions offer valuable foresight for users, allowing them to make forward-looking investment decisions based on data-driven projections.

- **Hyperparameter Tuning**:  
  Automatic optimization for Random Forest models to improve prediction stability and accuracy. This ensures the revenue growth predictions are as reliable as possible, making it a powerful tool for investors who rely on model-based forecasts.

- **Investment Ranking System**:  
  A normalized quantitative scoring system that ranks companies by profitability, valuation quality, and risk level. This ranking helps users quickly identify top investment candidates and compare them against each other in an objective, data-driven manner.

## How to Run
1. **Install dependencies**:
   Ensure Python 3.8 or above is installed, then run:
   ```bash
   pip install -r requirements.txt
2. Launch the application: streamlit run app.py
3. Access the dashboard:
Open your browser and go to:
http://localhost:8501 to interact with the tool.

Limitations

• Data Limitations:
The model relies only on historical annual financial data, which does not incorporate real-time market changes or external macroeconomic factors such as interest rates, inflation, or market sentiment.

• Educational Purpose:
All analysis, predictions, and rankings are for educational demonstration only and do not constitute professional financial or investment advice. The tool is intended to help users understand financial analysis concepts, not to be used as a financial advisor.

• Prediction Accuracy:
Accuracy may be affected by data limitations, sudden market changes, or external shocks not captured in the dataset. Additional research is recommended before investment decisions.

Why These Limitations Matter

The reliance on historical data means predictions may not fully reflect sudden market shifts. Excluding macroeconomic factors also limits long-term forecasting accuracy. For example, market sentiment or interest rate changes can significantly affect stock performance, but are not captured in the model’s data. Users should combine this tool with real-time market information for better decision-making.

Academic Purpose

This project is completed for the ACC102 Track4 Individual Assignment. It demonstrates the ability to build a practical financial analytics tool using Python, combining data cleaning, visualization, machine learning, and interactive design. The project showcases how data science and financial analysis can be integrated to offer valuable insights for decision-making.

Future Development

• Macroeconomic Data Integration:
Add interest rates, industry trends, and economic indicators for more holistic analysis. This would provide a more complete picture of how external factors affect company performance.

• Real-Time Data Support:
Integrate financial API updates for up-to-date information, ensuring users can access the latest financial data in real time for more accurate decision-making.

• Advanced Models:
Introduce more machine learning or deep learning methods to improve forecasting performance, especially for forecasting future market trends and company performance.

• Mobile Optimization:
Develop a mobile-friendly interface for easier access on smartphones and tablets, making the tool more accessible for investors and analysts on the go.