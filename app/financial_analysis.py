"""
Advanced Financial Analysis Module
Provides comprehensive loan risk assessment with proper calculations
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

class FinancialAnalyzer:
    """Comprehensive financial analysis for loan applications"""
    
    # Industry benchmarks (based on banking standards)
    PRIME_RATE = 0.075  # 7.5% annual
    DTI_THRESHOLD_EXCELLENT = 0.36
    DTI_THRESHOLD_ACCEPTABLE = 0.43
    DTI_THRESHOLD_RISKY = 0.50
    
    CREDIT_SCORE_EXCELLENT = 750
    CREDIT_SCORE_GOOD = 670
    CREDIT_SCORE_FAIR = 580
    CREDIT_SCORE_POOR = 500
    
    @staticmethod
    def calculate_dti_ratio(monthly_debt: float, monthly_income: float) -> float:
        """
        Calculate Debt-to-Income ratio (industry standard metric)
        DTI = (Total Monthly Debt Payments) / (Gross Monthly Income)
        """
        if monthly_income <= 0:
            return float('inf')
        return monthly_debt / monthly_income
    
    @staticmethod
    def estimate_monthly_payment(loan_amount: float, annual_rate: float = 0.075, years: int = 30) -> float:
        """
        Calculate monthly loan payment using standard amortization formula
        M = P[r(1+r)^n]/[(1+r)^n-1]
        where P = principal, r = monthly rate, n = number of payments
        """
        monthly_rate = annual_rate / 12
        n_payments = years * 12
        
        if monthly_rate == 0:
            return loan_amount / n_payments
        
        numerator = loan_amount * monthly_rate * (1 + monthly_rate) ** n_payments
        denominator = (1 + monthly_rate) ** n_payments - 1
        
        return numerator / denominator if denominator != 0 else loan_amount / n_payments
    
    @staticmethod
    def calculate_affordability_score(annual_income: float, loan_amount: float, 
                                     existing_debt: float, loan_term_years: int = 30) -> Dict:
        """
        Comprehensive affordability analysis
        Returns detailed breakdown of applicant's ability to repay
        """
        monthly_income = annual_income / 12
        monthly_existing_debt = existing_debt * 0.02  # Assume 2% monthly payment on existing debt
        
        # Calculate new loan payment
        monthly_loan_payment = FinancialAnalyzer.estimate_monthly_payment(loan_amount, 
                                                                          FinancialAnalyzer.PRIME_RATE, 
                                                                          loan_term_years)
        
        # Total monthly debt obligations
        total_monthly_debt = monthly_existing_debt + monthly_loan_payment
        
        # DTI with new loan
        front_end_dti = monthly_loan_payment / monthly_income  # Housing ratio
        back_end_dti = total_monthly_debt / monthly_income  # Total DTI
        
        # Discretionary income
        discretionary_income = monthly_income - total_monthly_debt
        
        # Affordability assessment
        if back_end_dti <= FinancialAnalyzer.DTI_THRESHOLD_EXCELLENT:
            affordability_rating = "EXCELLENT"
            risk_level = "Low"
        elif back_end_dti <= FinancialAnalyzer.DTI_THRESHOLD_ACCEPTABLE:
            affordability_rating = "ACCEPTABLE"
            risk_level = "Medium"
        elif back_end_dti <= FinancialAnalyzer.DTI_THRESHOLD_RISKY:
            affordability_rating = "RISKY"
            risk_level = "High"
        else:
            affordability_rating = "UNAFFORDABLE"
            risk_level = "Critical"
        
        return {
            'monthly_income': monthly_income,
            'monthly_loan_payment': monthly_loan_payment,
            'monthly_existing_debt': monthly_existing_debt,
            'total_monthly_debt': total_monthly_debt,
            'front_end_dti': front_end_dti,
            'back_end_dti': back_end_dti,
            'discretionary_income': discretionary_income,
            'affordability_rating': affordability_rating,
            'risk_level': risk_level,
            'can_afford': back_end_dti <= FinancialAnalyzer.DTI_THRESHOLD_RISKY
        }
    
    @staticmethod
    def analyze_credit_profile(credit_score: int, employment_years: int, 
                               existing_loans: int, credit_enquiries: int) -> Dict:
        """
        Comprehensive credit profile analysis
        """
        # Credit score assessment
        if credit_score >= FinancialAnalyzer.CREDIT_SCORE_EXCELLENT:
            credit_rating = "EXCELLENT"
            credit_risk = "Minimal"
        elif credit_score >= FinancialAnalyzer.CREDIT_SCORE_GOOD:
            credit_rating = "GOOD"
            credit_risk = "Low"
        elif credit_score >= FinancialAnalyzer.CREDIT_SCORE_FAIR:
            credit_rating = "FAIR"
            credit_risk = "Medium"
        elif credit_score >= FinancialAnalyzer.CREDIT_SCORE_POOR:
            credit_rating = "POOR"
            credit_risk = "High"
        else:
            credit_rating = "VERY POOR"
            credit_risk = "Critical"
        
        # Employment stability
        if employment_years >= 10:
            employment_rating = "HIGHLY STABLE"
        elif employment_years >= 5:
            employment_rating = "STABLE"
        elif employment_years >= 2:
            employment_rating = "MODERATE"
        else:
            employment_rating = "UNSTABLE"
        
        # Credit inquiry analysis (red flag if > 6 in 6 months)
        inquiry_impact = "NORMAL" if credit_enquiries <= 2 else \
                        "ELEVATED" if credit_enquiries <= 4 else \
                        "HIGH" if credit_enquiries <= 6 else "CRITICAL"
        
        # Existing loans assessment
        loan_burden = "LIGHT" if existing_loans <= 1 else \
                     "MODERATE" if existing_loans <= 3 else \
                     "HEAVY" if existing_loans <= 5 else "EXCESSIVE"
        
        return {
            'credit_score': credit_score,
            'credit_rating': credit_rating,
            'credit_risk': credit_risk,
            'employment_years': employment_years,
            'employment_rating': employment_rating,
            'existing_loans': existing_loans,
            'loan_burden': loan_burden,
            'credit_enquiries': credit_enquiries,
            'inquiry_impact': inquiry_impact,
            'overall_creditworthiness': credit_rating
        }
    
    @staticmethod
    def calculate_income_stability(annual_income: float, monthly_variance: float) -> Dict:
        """
        Analyze income stability and predictability
        """
        coefficient_of_variation = (monthly_variance / (annual_income / 12)) if annual_income > 0 else float('inf')
        
        if coefficient_of_variation <= 0.10:
            stability_rating = "HIGHLY STABLE"
            stability_risk = "Low"
        elif coefficient_of_variation <= 0.20:
            stability_rating = "STABLE"
            stability_risk = "Low"
        elif coefficient_of_variation <= 0.35:
            stability_rating = "MODERATE"
            stability_risk = "Medium"
        elif coefficient_of_variation <= 0.50:
            stability_rating = "UNSTABLE"
            stability_risk = "High"
        else:
            stability_rating = "HIGHLY UNSTABLE"
            stability_risk = "Critical"
        
        return {
            'annual_income': annual_income,
            'monthly_variance': monthly_variance,
            'coefficient_of_variation': coefficient_of_variation,
            'stability_rating': stability_rating,
            'stability_risk': stability_risk,
            'income_predictability': 1 - min(coefficient_of_variation, 1.0)
        }
    
    @staticmethod
    def generate_provider_recommendations(fraud_prob: float, affordability: Dict, 
                                         credit_profile: Dict, income_stability: Dict) -> List[Dict]:
        """
        Generate comprehensive recommendations for loan providers
        Returns actionable recommendations with risk mitigation strategies
        """
        recommendations = []
        
        # 1. Overall risk assessment
        if fraud_prob > 0.70:
            recommendations.append({
                'category': 'CRITICAL RISK',
                'priority': 'IMMEDIATE',
                'action': 'REJECT APPLICATION',
                'rationale': f'Fraud probability ({fraud_prob:.1%}) exceeds acceptable threshold. Multiple red flags detected.',
                'mitigation': [
                    'Report to fraud investigation unit',
                    'Verify all applicant information',
                    'Check for identity theft indicators',
                    'Review similar applications in database'
                ],
                'estimated_loss': '100% of loan amount' if fraud_prob > 0.85 else '70-100% of loan amount'
            })
        
        # 2. Affordability concerns
        if not affordability['can_afford']:
            recommendations.append({
                'category': 'AFFORDABILITY RISK',
                'priority': 'HIGH',
                'action': 'REDUCE LOAN AMOUNT OR REJECT',
                'rationale': f"Back-end DTI ({affordability['back_end_dti']:.1%}) exceeds {FinancialAnalyzer.DTI_THRESHOLD_RISKY:.1%} threshold. Applicant cannot sustainably afford this loan.",
                'mitigation': [
                    f"Reduce loan amount to maximum ${affordability['monthly_income'] * FinancialAnalyzer.DTI_THRESHOLD_ACCEPTABLE * 12 / 0.075:.0f}",
                    'Require co-signer with stable income',
                    'Extend loan term to reduce monthly payment',
                    'Require proof of additional income sources'
                ],
                'alternative_products': ['Smaller personal loan', 'Secured loan with collateral', 'Credit line instead of term loan']
            })
        
        # 3. Credit profile issues
        if credit_profile['credit_risk'] in ['High', 'Critical']:
            recommendations.append({
                'category': 'CREDIT HISTORY RISK',
                'priority': 'HIGH',
                'action': 'ENHANCED REVIEW REQUIRED',
                'rationale': f"Credit score ({credit_profile['credit_score']}) indicates {credit_profile['credit_rating']} credit profile with {credit_profile['credit_risk']} risk.",
                'mitigation': [
                    'Increase interest rate by 2-4% to compensate for risk',
                    'Require collateral or security',
                    'Mandate automated payment setup',
                    'Implement monthly payment monitoring',
                    'Require credit counseling completion'
                ],
                'monitoring': ['Weekly payment tracking', 'Early default warning system', 'Quarterly credit score updates']
            })
        
        # 4. Income stability concerns
        if income_stability['stability_risk'] in ['High', 'Critical']:
            recommendations.append({
                'category': 'INCOME STABILITY RISK',
                'priority': 'MEDIUM',
                'action': 'REQUIRE ADDITIONAL VERIFICATION',
                'rationale': f"Income variance ({income_stability['coefficient_of_variation']:.1%}) indicates {income_stability['stability_rating']} income. Repayment ability uncertain.",
                'mitigation': [
                    'Require 6 months of bank statements',
                    'Verify multiple income sources',
                    'Require employment contract verification',
                    'Build in payment buffer/reserve requirement',
                    'Consider escrow account for payment security'
                ],
                'conditions': [
                    'Maintain minimum balance equal to 3 months payments',
                    'Provide quarterly income documentation',
                    'Set up automatic payment from primary account'
                ]
            })
        
        # 5. Multiple inquiry red flag
        if credit_profile['inquiry_impact'] == 'CRITICAL':
            recommendations.append({
                'category': 'CREDIT SHOPPING CONCERN',
                'priority': 'MEDIUM',
                'action': 'INVESTIGATE MULTIPLE INQUIRIES',
                'rationale': f"{credit_profile['credit_enquiries']} recent credit inquiries detected. Indicates potential financial distress or fraud.",
                'mitigation': [
                    'Request explanation for multiple inquiries',
                    'Verify no recent loan approvals elsewhere',
                    'Check for identity theft indicators',
                    'Delay decision until inquiry reason clarified'
                ],
                'investigation_steps': [
                    'Pull full credit report with inquiry details',
                    'Contact other lenders who made inquiries',
                    'Verify applicant\'s stated reason for inquiries'
                ]
            })
        
        # 6. Excessive existing debt
        if credit_profile['loan_burden'] in ['HEAVY', 'EXCESSIVE']:
            recommendations.append({
                'category': 'DEBT OVERLOAD',
                'priority': 'HIGH',
                'action': 'REQUIRE DEBT CONSOLIDATION',
                'rationale': f"{credit_profile['existing_loans']} existing loans indicate over-leveraged position. New loan increases default risk.",
                'mitigation': [
                    'Offer debt consolidation product instead',
                    'Require payoff of 2-3 smallest loans before approval',
                    'Mandate debt management counseling',
                    'Set maximum total debt threshold'
                ],
                'alternative_approach': 'Convert to debt consolidation loan with lower rate, single payment'
            })
        
        # 7. Positive recommendations (if low risk)
        if fraud_prob < 0.30 and affordability['can_afford'] and credit_profile['credit_risk'] in ['Minimal', 'Low']:
            recommendations.append({
                'category': 'APPROVAL RECOMMENDATION',
                'priority': 'STANDARD',
                'action': 'APPROVE WITH STANDARD TERMS',
                'rationale': 'Applicant meets all underwriting criteria. Low fraud risk, adequate income, good credit profile.',
                'benefits': [
                    'Offer preferred interest rate',
                    'Consider pre-approval for future loans',
                    'Eligible for relationship banking benefits',
                    'Streamlined approval process'
                ],
                'upsell_opportunities': [
                    'Credit card with rewards',
                    'Checking/savings accounts',
                    'Investment products',
                    'Insurance products'
                ]
            })
        
        # 8. Employment stability bonus
        if credit_profile['employment_years'] >= 10 and fraud_prob < 0.50:
            recommendations.append({
                'category': 'EMPLOYMENT STABILITY',
                'priority': 'INFO',
                'action': 'POSITIVE FACTOR',
                'rationale': f"{credit_profile['employment_years']} years employment demonstrates stability and reliability.",
                'benefits': [
                    'Reduce interest rate by 0.25-0.50%',
                    'Waive certain origination fees',
                    'Fast-track approval process',
                    'Increase loan amount approval if requested'
                ]
            })
        
        return recommendations
    
    @staticmethod
    def explain_fraud_determination(fraud_prob: float, features: Dict, model_weights: Dict = None) -> Dict:
        """
        Comprehensive explanation of how fraud determination was made
        Breaks down the decision-making process transparently
        """
        explanation = {
            'fraud_probability': fraud_prob,
            'determination': 'FRAUD DETECTED' if fraud_prob > 0.70 else 'SUSPICIOUS' if fraud_prob > 0.50 else 'LOW RISK',
            'confidence_level': 'HIGH' if (fraud_prob > 0.80 or fraud_prob < 0.20) else 'MEDIUM' if (fraud_prob > 0.60 or fraud_prob < 0.40) else 'MODERATE',
            'methodology': 'Ensemble Machine Learning Model (4 algorithms)',
            'factors_analyzed': []
        }
        
        # Analyze each feature's contribution
        ilr = features.get('income_to_loan_ratio', 0)
        dsb = features.get('debt_service_burden', 0)
        clr = features.get('combined_liabilities_ratio', 0)
        
        if ilr > 5:
            explanation['factors_analyzed'].append({
                'factor': 'Income to Loan Ratio',
                'value': f'{ilr:.2f}',
                'benchmark': '< 3.0 (safe)',
                'assessment': 'RED FLAG - Loan amount significantly exceeds income capacity',
                'contribution_to_fraud': 'Very High',
                'weight': '25-30%',
                'explanation': f'Requesting ${ilr:.1f}x annual income is unrealistic and indicates potential fraud or inability to repay.'
            })
        
        if dsb > 0.43:
            explanation['factors_analyzed'].append({
                'factor': 'Debt Service Burden',
                'value': f'{dsb:.1%}',
                'benchmark': '< 36% (ideal), < 43% (acceptable)',
                'assessment': 'WARNING - Existing debt already high relative to income',
                'contribution_to_fraud': 'High',
                'weight': '20-25%',
                'explanation': f'Existing debt consumes {dsb:.1%} of income. Industry standard is < 43%. Additional loan will worsen situation.'
            })
        
        if clr > 5:
            explanation['factors_analyzed'].append({
                'factor': 'Combined Liabilities Ratio',
                'value': f'{clr:.2f}',
                'benchmark': '< 3.5 (manageable)',
                'assessment': 'CRITICAL - Total debt would exceed sustainable levels',
                'contribution_to_fraud': 'Very High',
                'weight': '25-30%',
                'explanation': f'Total debt of {clr:.1f}x income is unmanageable. Indicates desperation or fraudulent intent.'
            })
        
        return explanation
