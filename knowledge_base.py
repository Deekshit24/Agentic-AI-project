"""
knowledge_base.py
-----------------
10 curated knowledge-base documents for MediCare General Hospital, Hyderabad.
Each document covers ONE specific topic (100-500 words) and is stored in ChromaDB.
"""

DOCUMENTS = [
    {
        "id": "doc_001",
        "topic": "OPD Timings",
        "text": (
            "MediCare General Hospital OPD (Out-Patient Department) operates six days a week, "
            "Monday through Saturday. Morning OPD runs from 8:00 AM to 1:00 PM. "
            "Evening OPD is available from 5:00 PM to 8:00 PM. "
            "Sunday OPD is closed, but the Emergency Department remains open 24 hours on all days "
            "including Sundays and public holidays. "
            "Registration for OPD patients opens 30 minutes before each session. "
            "Walk-in patients are welcome, but prior appointments are strongly recommended to "
            "reduce waiting time. The OPD registration counter is located on the ground floor "
            "near the main entrance. Patients are advised to carry a valid photo ID and any "
            "previous medical records during their visit. "
            "For senior citizens (60+) and differently-abled patients, dedicated fast-track "
            "counters are available during both morning and evening sessions."
        ),
    },
    {
        "id": "doc_002",
        "topic": "Doctors and Specialties",
        "text": (
            "MediCare General Hospital has a team of 45 specialist doctors across 12 departments. "
            "Cardiology is led by Dr. Ramesh Naidu (Senior Interventional Cardiologist), "
            "available Monday, Wednesday, and Friday mornings. "
            "Orthopedics is headed by Dr. Priya Sharma (Joint Replacement Specialist), "
            "available Tuesday and Thursday mornings and all evenings. "
            "Neurology is covered by Dr. Anil Kumar (Consultant Neurologist), "
            "available Monday through Thursday mornings. "
            "Pediatrics is managed by Dr. Sunita Reddy (Child Specialist), "
            "available daily during both OPD sessions. "
            "General Medicine is led by Dr. Venkat Rao, available all six days. "
            "Gynecology and Obstetrics is handled by Dr. Meena Patel, "
            "available Monday through Saturday mornings. "
            "To check real-time doctor availability or book a specific doctor's slot, "
            "please call our helpline at 040-66001100 or use the appointment desk on the ground floor."
        ),
    },
    {
        "id": "doc_003",
        "topic": "OPD Consultation Fees",
        "text": (
            "MediCare General Hospital OPD consultation fees vary by department. "
            "General Medicine consultation costs Rs. 300 per visit. "
            "Specialist consultations (Cardiology, Neurology, Orthopedics, Gynecology) cost Rs. 500 per visit. "
            "Senior consultant and HOD-level appointments cost Rs. 700 per visit. "
            "Follow-up consultations within 7 days of the original visit are charged at 50% of the initial fee, "
            "provided the patient shows the original receipt. "
            "Pediatric consultations are Rs. 400 per visit. "
            "Emergency consultations have a fixed surcharge of Rs. 200 in addition to the consultation fee. "
            "Fees are payable at the registration counter (cash, debit/credit cards, UPI accepted). "
            "Patients holding active corporate tie-up cards may be eligible for fee waivers — "
            "please confirm at the billing counter. "
            "All prices are inclusive of GST and subject to revision. "
            "For the most current fee schedule, contact our helpline at 040-66001100."
        ),
    },
    {
        "id": "doc_004",
        "topic": "Insurance and Cashless Coverage",
        "text": (
            "MediCare General Hospital is empanelled with over 30 insurance providers "
            "for cashless treatment. "
            "Major insurers include Star Health Insurance, ICICI Lombard, HDFC Ergo, "
            "New India Assurance, United India Insurance, Bajaj Allianz, and Niva Bupa. "
            "Ayushman Bharat (PM-JAY) scheme is accepted for eligible beneficiaries. "
            "CGHS (Central Government Health Scheme) and ECHS (Ex-Servicemen) beneficiaries "
            "are also treated on a cashless basis. "
            "To avail cashless treatment, patients must present a valid insurance card and "
            "a government-issued photo ID at the Insurance Help Desk (Ground Floor, Counter 4) "
            "at least 2 hours before a planned procedure. "
            "For emergency admissions, cashless pre-authorisation is initiated by the hospital "
            "on the patient's behalf. "
            "Reimbursement claims assistance is available at the billing department. "
            "For queries about a specific insurer or policy coverage, "
            "call 040-66001100 or visit the insurance desk between 9 AM and 5 PM on weekdays."
        ),
    },
    {
        "id": "doc_005",
        "topic": "Appointment Booking",
        "text": (
            "Appointments at MediCare General Hospital can be booked through three channels: "
            "phone, in-person, or the hospital website. "
            "Phone bookings: Call 040-66001100 between 8:00 AM and 8:00 PM, Monday to Saturday. "
            "In-person bookings: Visit the Appointment Desk on the ground floor during OPD hours. "
            "Online bookings: Visit www.medicarehyd.in and select the 'Book Appointment' option. "
            "Patients are required to provide their full name, contact number, department, "
            "and preferred date and time slot. "
            "Confirmation SMS is sent within 15 minutes of booking. "
            "Cancellations must be made at least 2 hours before the scheduled appointment "
            "to avoid a cancellation charge of Rs. 100. "
            "For doctor-specific appointments, quote the doctor's name when booking. "
            "Walk-ins are accepted subject to availability but may involve longer wait times. "
            "Emergency appointments do not require pre-booking — proceed directly to the "
            "Emergency Department on the ground floor."
        ),
    },
    {
        "id": "doc_006",
        "topic": "Emergency Services",
        "text": (
            "MediCare General Hospital Emergency Department (ED) operates 24 hours a day, "
            "7 days a week, 365 days a year including all public holidays. "
            "Emergency helpline number: 040-66001199 (dedicated emergency line). "
            "Main hospital number: 040-66001100. "
            "The Emergency Department is located on the ground floor with a separate ambulance bay. "
            "Services available in Emergency: Trauma and accident care, cardiac emergency "
            "(with on-call cardiologist), stroke management, acute abdomen, obstetric emergencies, "
            "pediatric emergencies, poisoning, and burns. "
            "Ambulance service is available 24/7 by calling 040-66001199. "
            "Emergency triage is performed immediately upon arrival. "
            "All emergency cases are attended regardless of the patient's ability to pay upfront. "
            "Billing is settled after stabilisation. "
            "ICU with 20 beds, Ventilators, and a Defibrillator are available in the ED area."
        ),
    },
    {
        "id": "doc_007",
        "topic": "Pharmacy Services",
        "text": (
            "MediCare General Hospital has an in-house pharmacy located on the ground floor "
            "near the main exit. "
            "Pharmacy hours: 7:00 AM to 10:00 PM on all days including Sundays. "
            "A 24-hour emergency pharmacy is available near the Emergency Department "
            "for critical medications. "
            "The pharmacy stocks a wide range of generic and branded medicines, "
            "surgical consumables, and health supplements. "
            "Discounts: 10% discount on branded medicines and 20% on generics for in-patients. "
            "OPD patients are not eligible for the in-patient discount. "
            "Prescriptions from MediCare doctors are given priority dispensing (within 15 minutes). "
            "External prescriptions are also accepted and dispensed subject to availability. "
            "Home delivery of medicines is available for discharged patients within 10 km of the hospital "
            "by calling 040-66001155. "
            "For medication queries, speak to the pharmacist at the counter — "
            "they do not provide medical advice but can clarify dosage instructions on the prescription label."
        ),
    },
    {
        "id": "doc_008",
        "topic": "Laboratory and Diagnostic Services",
        "text": (
            "MediCare General Hospital's NABL-accredited diagnostic laboratory is open from "
            "6:00 AM to 8:00 PM on all days. "
            "Sample collection for routine blood tests, urine tests, and culture tests "
            "is available from 6:00 AM to 11:00 AM for best fasting-sample compliance. "
            "Emergency lab services (CBC, blood sugar, electrolytes, troponin, etc.) "
            "are available 24 hours. "
            "Radiology: X-Ray, Ultrasound, and ECG available from 8:00 AM to 8:00 PM. "
            "CT Scan and MRI: Available from 9:00 AM to 6:00 PM on weekdays and 9:00 AM to 2:00 PM on Saturdays. "
            "Reports for routine tests are ready within 6-8 hours. "
            "STAT (urgent) results are delivered within 1-2 hours. "
            "Home sample collection is available on request for an additional fee of Rs. 200 "
            "by calling 040-66001133. "
            "Digital reports are sent via SMS/email and are also available at the report counter on the first floor."
        ),
    },
    {
        "id": "doc_009",
        "topic": "Health Packages",
        "text": (
            "MediCare General Hospital offers four annual health check-up packages. "
            "Basic Health Package (Rs. 999): CBC, blood sugar (fasting), lipid profile, "
            "urine routine, BMI check, and a general physician consultation. "
            "Comprehensive Health Package (Rs. 2,499): All tests in Basic plus "
            "thyroid profile, liver function test, kidney function test, "
            "chest X-ray, ECG, and a specialist consultation. "
            "Executive Health Package (Rs. 4,999): All tests in Comprehensive plus "
            "2D Echo, ultrasound abdomen, eye check-up, dental check-up, "
            "and a consultation with two specialists. "
            "Senior Citizen Package (Rs. 3,499): Specially designed for patients above 60 years "
            "including bone density scan, vision test, hearing test, "
            "cardiac screening, diabetic profile, and a geriatrician consultation. "
            "All packages include a free follow-up consultation within 30 days of the check-up. "
            "Packages can be booked at the health check-up desk (first floor) or by calling 040-66001144. "
            "Corporate bulk bookings of 10+ packages receive an additional 15% discount."
        ),
    },
    {
        "id": "doc_010",
        "topic": "Hospital Facilities and General Information",
        "text": (
            "MediCare General Hospital is a 350-bed multi-specialty hospital located in Hyderabad. "
            "The hospital has 12 specialty departments, 3 operation theatres, a 20-bed ICU, "
            "and a 10-bed NICU. "
            "Facilities: Free Wi-Fi in all patient areas, wheelchair access on all floors, "
            "two lifts and one goods lift, a cafeteria on the second floor open from 7 AM to 9 PM, "
            "a patient lounge on each ward floor, and a dedicated prayer room on the third floor. "
            "Parking: Basement parking for 150 cars and motorcycle parking at the rear entrance (free for 2 hours). "
            "Visiting hours: 11:00 AM to 1:00 PM and 5:00 PM to 7:00 PM daily. "
            "ICU visiting: One visitor per patient, 10 minutes per visit, between 12 PM and 12:30 PM only. "
            "Main helpline: 040-66001100 | Emergency: 040-66001199 "
            "Address: MediCare General Hospital, Road No. 12, Banjara Hills, Hyderabad – 500034. "
            "The hospital is accredited by NABH (National Accreditation Board for Hospitals)."
        ),
    },
    {
        "id": "doc_011",
        "topic": "Admission and Discharge Process",
        "text": (
            "Admission to MediCare General Hospital can be planned (elective) or emergency-based. "
            "Planned Admissions: A doctor's referral slip is required. Patients report to the "
            "Admission Counter on the ground floor with a valid ID and the doctor's advice slip. "
            "A deposit is collected at the time of admission based on the expected procedure — "
            "General Ward: Rs. 5,000, Semi-Private Room: Rs. 10,000, Private Room: Rs. 15,000. "
            "For insured patients, the deposit is waived upon submission of the pre-authorisation letter. "
            "Emergency Admissions: No pre-deposit required; billing is settled post-stabilisation. "
            "Discharge Process: The treating doctor issues a discharge note. "
            "The nursing team prepares the discharge summary. "
            "Final billing is cleared at the billing counter on the ground floor. "
            "Discharge time is before 11:00 AM to avoid an additional room charge for the day. "
            "Discharge summary, investigation reports, and prescriptions are provided at discharge. "
            "For queries about admission, call 040-66001100."
        ),
    },
    {
        "id": "doc_012",
        "topic": "COVID-19 and Infection Control Policy",
        "text": (
            "MediCare General Hospital follows all current government guidelines on infection control. "
            "Patients and visitors are requested to use hand sanitiser at all entry points. "
            "Masks are recommended but not mandatory in general OPD areas as per current guidelines; "
            "masks remain mandatory inside the ICU, NICU, and operation theatre zones. "
            "Patients with active fever, cough, or respiratory symptoms are requested to inform the "
            "registration desk so they can be directed to the appropriate triage zone. "
            "The hospital conducts regular deep cleaning and air-quality checks in all clinical areas. "
            "Visitors are limited to one per in-patient to minimise infection risk. "
            "COVID-19 testing is available in the laboratory on request. "
            "For the latest infection control policies or any isolation-related queries, "
            "contact the Infection Control Nurse via the nursing station on each floor "
            "or call 040-66001100."
        ),
    },
]
