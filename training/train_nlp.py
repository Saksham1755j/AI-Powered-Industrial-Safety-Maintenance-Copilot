"""
Refined Training Script for Incident Classification NLP Model
Trains on a comprehensive, balanced industrial safety corpus (250+ samples across 5 classes).
Uses TF-IDF feature extraction with sublinear term weighting and calibrated classification.
Eliminates class bias and optimizes accuracy across all regulatory categories.
"""

import os
import sys

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from config.settings import NLP_MODEL_PATH

EXPANDED_INCIDENT_CORPUS = [
    # =========================================================================
    # CLASS 0: PPE violation (50 diverse samples)
    # =========================================================================
    ("Worker entered construction site without hard hat or helmet", 0),
    ("Employee observed in crane zone missing high visibility safety vest", 0),
    ("Technician handling corrosive solvent chemicals without protective nitrile gloves", 0),
    ("Person in machine shop not wearing ANSI safety eye protection goggles", 0),
    ("Worker in grinding bay missing mandatory polycarbonate face shield", 0),
    ("Operator wearing casual sneakers instead of steel toe safety boots", 0),
    ("Missing respiratory protection mask in spray painting and coating chamber", 0),
    ("Unprotected personnel observed walking near active forklift loading aisle", 0),
    ("Worker removed hardhat while operating vibrating conveyor feeder", 0),
    ("Safety vest not worn by external contractor during equipment maintenance", 0),
    ("Missing personal protective equipment helmet and vest in loading bay area", 0),
    ("Employee found without required safety glasses during arc welding operation", 0),
    ("Technician entering confined vessel without particulate respirator mask", 0),
    ("Scaffold rigger working at 6 meters elevation without safety helmet strapped", 0),
    ("Warehouse operator handling heavy pallets without leather protective gloves", 0),
    ("Maintenance crew member operating lathe without approved safety eyewear", 0),
    ("Contractor entering high-noise turbine hall without earmuffs or hearing protection", 0),
    ("Machinist wearing loose neck scarf and no hairnet near rotating spindle", 0),
    ("Forklift assistant spotted on flatbed trailer without high-vis yellow vest", 0),
    ("Chemical transfer operator missing rubber apron and chemical splash goggles", 0),
    ("Pipefitter grinding flange without eye protection resulting in near miss", 0),
    ("Laborer observed in hardhat required zone wearing ordinary baseball cap", 0),
    ("Electrician opening live MCC panel without arc-rated face shield and gloves", 0),
    ("Foundry worker near molten aluminum furnace without heat-resistant reflective suit", 0),
    ("Sandblasting contractor operating nozzle without supplied-air respirator hood", 0),
    ("Cleaning staff mixing bleaching agent without vapor cartridge mask", 0),
    ("Personnel detected without fluorescent vest in truck maneuvering yard", 0),
    ("Line worker caught without cut-resistant gloves while replacing guillotine blade", 0),
    ("Contract worker climbing vertical ladder without fall arrest harness clipped", 0),
    ("Inspector entering quarry excavation pit without high-visibility protective jacket", 0),
    ("Operator observed using drill press without safety goggles or chip guard", 0),
    ("Worker standing directly beneath suspended load without protective helmet", 0),
    ("Maintenance technician servicing boiler burner without thermal safety gloves", 0),
    ("Warehouse picker operating order picker platform without lanyard harness", 0),
    ("Welding assistant watching torch flame without dark shade filter goggles", 0),
    ("Technician dispensing battery acid without emergency face shield and apron", 0),
    ("Driver dismounted tractor in active yard without wearing Class 3 safety vest", 0),
    ("Roofer working near skylight perimeter without fall protection harness", 0),
    ("Millwright assembling drive chains without heavy duty leather safety gloves", 0),
    ("Operator walking through wood chipping station without dust respirator mask", 0),
    ("Personnel standing on slippery chemical wash platform without non-slip boots", 0),
    ("Contractor entering hazardous biological waste area without full Tyvek suit", 0),
    ("Technician checking ammonia chiller without full-face respirator ready", 0),
    ("Apprentice handling sheet metal edges without Kevlar cut protection gloves", 0),
    ("Worker operating hydraulic shear press without eye glasses or foot guard", 0),
    ("Inspector standing on railway loading track without reflective orange vest", 0),
    ("Painter spraying epoxy primer without dual-cartridge organic vapor respirator", 0),
    ("Machine operator adjusting roller nip point without wearing safety glasses", 0),
    ("Personnel spotted on construction staging bay with missing chin strap on helmet", 0),
    ("Worker operating handheld pneumatic breaker without anti-vibration gloves", 0),

    # =========================================================================
    # CLASS 1: Unsafe working condition (50 diverse samples)
    # =========================================================================
    ("Oil slick and grease spill located near primary walkway creating slip hazard", 1),
    ("High voltage electrical cabinet left unlocked and unattended on shop floor", 1),
    ("Blocked emergency fire exit door obstructed by wooden cargo pallets in bay B", 1),
    ("Loose electrical wiring hanging exposed near metal scaffolding and walkway", 1),
    ("Missing handrail and kickplate on elevated catwalk above chemical mixing tanks", 1),
    ("Defective wooden ladder with cracked rungs used for overhead pipe repair", 1),
    ("Water leakage accumulating directly beneath heavy induction motor junction box", 1),
    ("Trip hazard caused by unspooled pneumatic hose stretched across main aisle", 1),
    ("Poor ventilation causing toxic solvent fumes buildup in solvent storage room", 1),
    ("Overcrowded storage bay blocking unobstructed access to safety eyewash station", 1),
    ("Slippery floor surface without wet floor caution warning cones placed", 1),
    ("Unguarded rotating machine nip points on packaging conveyor line", 1),
    ("Inadequate lighting in basement pump gallery creating severe tripping danger", 1),
    ("Unsecured gas cylinders standing upright without safety retention chains", 1),
    ("Emergency eye wash inspection tag expired with low water flow pressure", 1),
    ("Deep pothole in forklift transit corridor causing unstable load tipping risk", 1),
    ("Corroded grating on platform above acid wash tank showing structural flex", 1),
    ("Temporary electrical extension cord routed through puddle of coolant", 1),
    ("Severe dust accumulation on overhead structural beams near furnace", 1),
    ("Emergency exit sign illumination bulb burned out in secondary stairwell", 1),
    ("Overhead crane limit switch bypassed during weekend maintenance shift", 1),
    ("Missing guard rail around open floor pit during concrete slurry pouring", 1),
    ("Flammable solvent drums stored directly adjacent to heat treatment oven", 1),
    ("Improperly stacked shipping crates leaning at dangerous angle over walkway", 1),
    ("Stairway handrail loose and detached from concrete wall anchor bolts", 1),
    ("Aisle markings completely worn away in busy forklift pedestrian crossing zone", 1),
    ("Excessive ambient temperature exceeding 44C in furnace control booth", 1),
    ("Exhaust ventilation duct disconnected venting welding fumes back into workshop", 1),
    ("Missing toe boards on scaffolding allowing tools to roll off onto workers below", 1),
    ("Overpressurized hydraulic line bulging and rubbing against sharp steel corner", 1),
    ("Blocked fire sprinkler heads obstructed by high storage racks within 18 inches", 1),
    ("Chemical container missing GHS hazard warning label and identification", 1),
    ("Defective dead-man switch on handheld grinder held down with electrical tape", 1),
    ("Unanchored structural pallet racking showing visible forklift collision dent", 1),
    ("Oxygen and acetylene tanks stored together without mandatory 20ft firewall", 1),
    ("Shattered glass window in overhead crane cab creating falling shard hazard", 1),
    ("Conveyor emergency pull cord disconnected and tied off at terminal switch", 1),
    ("Corrosive liquid dripping from overhead flanged joint onto pedestrian path", 1),
    ("Severe mechanical vibration of floor grating near vibrating screening deck", 1),
    ("Lifting sling showing frayed fibers, knotting, and severe abrasion wear", 1),
    ("Electrical switchboard covered in metallic dust accumulation in grinding shop", 1),
    ("Unventilated battery charging room emitting noticeable hydrogen gas odor", 1),
    ("Safety interlock switch on centrifuge lid defeated by inserted magnet", 1),
    ("Excavation trench exceeding 5 feet depth without shoring or trench box installed", 1),
    ("Sharp jagged metal flash protruding into narrow employee access corridor", 1),
    ("Confined space manhole left open without safety barricade or warning signage", 1),
    ("Hot steam pipe lacking thermal insulation jacket at head height along aisle", 1),
    ("Overloaded electrical power strip showing visible thermal scorch marks", 1),
    ("Emergency shower obstructed by stored maintenance toolboxes and ladders", 1),
    ("Damaged rubber insulation on 480V three-phase portable generator cable", 1),

    # =========================================================================
    # CLASS 2: Equipment concern (50 diverse samples)
    # =========================================================================
    ("Centrifugal water pump displaying abnormal screeching bearing noise and heat", 2),
    ("Air compressor discharge temperature exceeding 92 degrees Celsius warning limit", 2),
    ("Heavy vibration detected in rotary induction motor shaft flexible coupling", 2),
    ("Hydraulic pressure fluctuating erratically on 500-ton hydraulic press line", 2),
    ("Cooling fan belt loose and slipping noticeably on primary ventilation blower", 2),
    ("Conveyor belt misaligned and rubbing severely against structural steel frame", 2),
    ("Gearbox oil level severely depleted with milky emulsification and foaming", 2),
    ("Overheating electric motor stator winding triggering thermal overload switch", 2),
    ("Steam valve leaking high pressure vapor at bonnet flange gasket sealing ring", 2),
    ("Excessive acoustic noise from drive shaft suggesting gear tooth pitting breakdown", 2),
    ("Pump cavitation observed accompanied by sharp drop in fluid discharge pressure", 2),
    ("Bearing housing temperature exceeding 85 degrees Celsius thermal warning limit", 2),
    ("Rotary kiln drive pinion displaying uneven tooth flank wear pattern", 2),
    ("Chilled water refrigeration circuit compressor short-cycling every 45 seconds", 2),
    ("Ball bearing outer race showing electrical pitting fluting from VFD harmonics", 2),
    ("Heavy mechanical unbalance causing 8 mm per sec vibration on exhaust fan", 2),
    ("Hydraulic fluid reservoir contaminated with black particulate matter and sludge", 2),
    ("Air intake filter differential pressure gauge reading in deep red danger zone", 2),
    ("Drive chain slack excessive with repeated jumping on drive sprocket teeth", 2),
    ("Mechanical face seal leaking product slurry on slurry transfer pump 03", 2),
    ("Turbine governor valve hunting erratically between 30% and 75% stroke", 2),
    ("Excessive motor current draw running 25% above nameplate full-load amps", 2),
    ("Heat exchanger tube bundle plugged with severe calcium carbonate scale", 2),
    ("Blower impeller blade showing localized erosion pitting and loss of metal", 2),
    ("Pneumatic cylinder rod bent causing binding and erratic stroke movement", 2),
    ("Centrifugal separator bowl vibration tripping automatic seismic shutdown sensor", 2),
    ("Lubrication oil pump pressure dropping below 1.5 bar minimum operating spec", 2),
    ("Coupling elastomer insert sheared in half causing severe angular misalignment", 2),
    ("Transformer oil analysis revealing elevated dissolved hydrogen and ethylene gases", 2),
    ("Cooling tower induced draft fan gearbox vibrating severely at 1X running speed", 2),
    ("Boiler feedwater valve stem packed gland leaking high pressure condensate", 2),
    ("Induction furnace cooling water flow switch failing to register minimum rate", 2),
    ("Vacuum pump ultimate vacuum pressure degraded by 40% from baseline curve", 2),
    ("Stator winding insulation resistance megger test measured below 2 Megaohms", 2),
    ("Rotary air compressor screw element exhibiting metallic grinding friction sound", 2),
    ("Elevator hoist rope showing broken exterior crown wires during monthly check", 2),
    ("Variable frequency drive inverter module throwing recurrent overcurrent fault", 2),
    ("Pressure relief safety valve popping open 15 psi below certified set pressure", 2),
    ("Centrifugal pump impeller clearance ring worn beyond maximum allowed tolerance", 2),
    ("Motor non-drive end sleeve bearing temperature rising at 2C per minute", 2),
    ("Severe cavitation erosion on bronze impeller vanes of cooling tower pump", 2),
    ("Grease seal blown out on spherical roller bearing housing on vibrating screen", 2),
    ("Air compressor oil separator delta pressure exceeding 1.3 bar replacement point", 2),
    ("Diesel backup generator engine hunting and fluctuating frequency +/- 4 Hz", 2),
    ("Hydraulic proportional directional valve sticking in open position during cycle", 2),
    ("High pressure boiler sight glass dirty with steam erosion etching on quartz", 2),
    ("Agitator shaft steady bearing worn out causing severe whip and radial runout", 2),
    ("Brake pads on heavy overhead crane bridge trolley worn down to rivet heads", 2),
    ("Chiller condenser head pressure high due to biological fouling on tube sheets", 2),
    ("Reciprocating compressor piston ring blowby causing crankcase over-pressurization", 2),

    # =========================================================================
    # CLASS 3: Fire or smoke observation (50 diverse samples)
    # =========================================================================
    ("Dense black smoke observed rising from secondary transformer vault substation", 3),
    ("Small electrical fire spotted near conveyor motor control panel cabinet", 3),
    ("Chemical vapor ignition hazard with acrid burning plastic odor in bay 3", 3),
    ("Sparks showering from faulty overhead crane busbar trolley collector shoe", 3),
    ("Fire extinguisher pressure gauge indicates empty discharge during inspection", 3),
    ("Hot grinding sparks igniting wooden packaging pallets in fabrication area", 3),
    ("Thermal imaging camera detected 280C extreme hot spot inside breaker box", 3),
    ("Smoldering rags saturated with solvent and linseed oil found in waste bin", 3),
    ("Automated fire alarm siren sounded in diesel generator standby enclosure", 3),
    ("White smoke billowing from overheated friction brake on overhead hoist motor", 3),
    ("Combustible wood dust accumulation smoldering near furnace exhaust ducting", 3),
    ("Gas leak alarm activated near liquefied petroleum gas storage tank manifold", 3),
    ("Open flame flashback observed in oxy-acetylene torch cutting station hose", 3),
    ("Thermal runaway detected in uninterruptible power supply lithium battery rack", 3),
    ("Conveyor rubber belt smoking and burning due to seized head pulley friction", 3),
    ("Fire sprinkler head discharged water above secondary annealing heat treat oven", 3),
    ("Burning insulation odor traced to shorted fluorescent light ballast overhead", 3),
    ("Visible flames emerging from dust collection baghouse hopper on roof", 3),
    ("Welding slag ignited cardboard packaging boxes stored too close to booth", 3),
    ("Flammable solvent vapor cloud formed after drum puncture in paint mixing room", 3),
    ("Emergency fire door fusible link melted triggering automatic fire shutter drop", 3),
    ("Smoke detector in server room signaling ionization stage 2 alarm condition", 3),
    ("Heated thermal oil leak smoking upon contact with uninsulated boiler casing", 3),
    ("Static electricity spark during powder bulk transfer ignited dust cloud flash", 3),
    ("Overheated hydraulic oil spray mist contacting hot exhaust manifold flames", 3),
    ("Smoldering embers discovered in metal grinding swarf extraction cyclone", 3),
    ("Propane forklift cylinder valve leaking liquid gas with visible freezing frost", 3),
    ("Halon fire suppression system pre-discharge warning strobe flashing in vault", 3),
    ("Burning rubber smell and smoke coming from jammed V-belt pulley drive", 3),
    ("Charred electrical wiring harness found inside automated packaging robot base", 3),
    ("Fire hose cabinet glass broken and nozzle brass coupling stolen or missing", 3),
    ("Flames licking out of furnace inspection observation port during burner pulse", 3),
    ("Spontaneous combustion of oily cotton polishing mops in waste disposal drum", 3),
    ("Natural gas detector reading 45% of lower explosive limit in boiler house", 3),
    ("Sparks from plasma cutter penetrating safety fire blanket onto tarpaulin", 3),
    ("Electrical arc flash incident occurred while racking out 4160V circuit breaker", 3),
    ("Smoke emerging from overheated motor termination junction box during startup", 3),
    ("Thermal fuse blew with loud pop and smoke plume in battery rectifier rack", 3),
    ("Fire water ring main booster pump kicked on following sudden pressure drop", 3),
    ("Chemical reaction in waste solvent carboy producing rapid bubbling and smoke", 3),
    ("Heat detector trigger in paint spray booth activated CO2 flood suppression", 3),
    ("Ruptured flexible hydraulic line spraying fluid onto 350C engine exhaust", 3),
    ("Smoldering plastic conduit near steam line melting insulation wires inside", 3),
    ("Overhead crane resistor bank glowing bright cherry red with smoke emissions", 3),
    ("Combustible gas sensor reading high hydrocarbons in wastewater lift station", 3),
    ("Blown capacitor in power factor correction bank ruptured with smoke venting", 3),
    ("Sparks from drop saw falling into floor expansion joint filled with foam sealant", 3),
    ("Fire barrier wall penetration seal compromised during contractor cable pull", 3),
    ("Flammable aerosol can exploded after being left on hot compressor casing", 3),
    ("Dense acrid grey smoke spreading through HVAC supply ducts across level 2", 3),

    # =========================================================================
    # CLASS 4: Other incident (50 diverse samples)
    # =========================================================================
    ("Unauthorized visitor entered plant floor without security visitor badge", 4),
    ("Discrepancy in hazardous material chemical inventory ledger during shift audit", 4),
    ("Contractor safety induction certification expired and denied access at gate", 4),
    ("Routine environmental perimeter boundary noise compliance audit completed", 4),
    ("Near miss report filed regarding forklift sudden braking at pedestrian crossing", 4),
    ("Emergency backup two-way radio communication test conducted successfully", 4),
    ("First aid kit medical supplies replenished following monthly compliance check", 4),
    ("Operator reported minor finger pinch while adjusting pneumatic clamp guard", 4),
    ("Shift changeover handover log missing maintenance technician sign-off signature", 4),
    ("Plant yard perimeter security lighting outage along north fence boundary", 4),
    ("Ergonomic workstation assessment request submitted for final inspection line", 4),
    ("Quarterly plant emergency evacuation drill completed in 3 minutes 45 seconds", 4),
    ("Automated external defibrillator AED battery indicator flashing yellow warning", 4),
    ("Lost property report filed for calibration torque wrench in tool crib", 4),
    ("Pallet jack hydraulic cylinder leaking mild non-hazardous oil in dispatch", 4),
    ("Driver delivery paperwork missing bill of lading safety data sheet SDS", 4),
    ("Dispute between contractor and logistics supervisor over loading dock priority", 4),
    ("Annual ISO 14001 environmental surveillance audit preparation meeting", 4),
    ("Drinking water fountain filter cartridge replaced in employee canteen", 4),
    ("Security turnstile at pedestrian gate 2 jammed during shift change rush", 4),
    ("Forklift telematics key fob lost by night shift operations team", 4),
    ("Minor scrape on forklift mast counterweight after brushing racking protector", 4),
    ("Safety committee monthly walkabout conducted through warehouse zones A and B", 4),
    ("Speeding warning issued to courier van traveling 25 kmh in 10 kmh plant zone", 4),
    ("Contractor parking in designated fire lane near main warehouse roller door", 4),
    ("Employee suggestions box reviewed for plant safety improvements during meeting", 4),
    ("Calibration certificate expired on portable digital sound level meter device", 4),
    ("Notice of planned municipal water supply pressure reduction for Tuesday morning", 4),
    ("Security camera 14 angle shifted by wind gust requiring technician realignment", 4),
    ("Routine eye wash monthly flush test logged in facility maintenance database", 4),
    ("Near miss report logged when plastic tote bin fell 1 meter off conveyor chute", 4),
    ("Safety shoes voucher distribution completed for annual union entitlement", 4),
    ("Visitor safety video presentation tablet in reception crashed during loading", 4),
    ("Inventory count conducted on spare safety helmets and vests in safety storeroom", 4),
    ("Smoking observed in non-designated outdoor smoking shelter area near parking", 4),
    ("Spill response training kit inspection completed with all absorbent pads accounted", 4),
    ("Employee medical surveillance audiogram scheduling notice issued for bay 4", 4),
    ("Weather advisory received for heavy thunderstorm and potential localized flooding", 4),
    ("Overdue preventative maintenance work order flagged in CMMS computer software", 4),
    ("Safety data sheet binder updated with revised chemical manufacturer documents", 4),
    ("Scrap metal collection truck arrived without wheel chocks deployed at bay", 4),
    ("Incident review meeting held to debrief last month slip trip fall statistics", 4),
    ("Facility badge reader failed to scan biometric fingerprint on turnstile 3", 4),
    ("Annual testing of lightning protection grounding rods conducted by contractor", 4),
    ("Worker submitted ergonomic report regarding excessive reach on assembly table", 4),
    ("Vendor delivered incorrect grade of ISO 68 hydraulic oil requiring return", 4),
    ("Pest control routine inspection completed in warehouse dry goods storage", 4),
    ("Safety posters in breakroom updated with new heat stress prevention guidelines", 4),
    ("Administrative delay in issuing hot work permit for rooftop welding project", 4),
    ("Plant emergency assembly point signboard damaged by reversing box truck", 4)
]

def train_incident_classifier(
    save_model_path: str = NLP_MODEL_PATH,
    save_meta_path: str = NLP_MODEL_PATH.replace(".pt", "_meta.joblib")
) -> dict:
    texts = [item[0] for item in EXPANDED_INCIDENT_CORPUS]
    labels = [item[1] for item in EXPANDED_INCIDENT_CORPUS]

    # Stratified 80/20 train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.20, random_state=42, stratify=labels
    )

    # Word n-grams with sublinear term frequency
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
        min_df=1
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Soft Voting Ensemble
    clf = VotingClassifier(
        estimators=[
            ('lr', LogisticRegression(C=12.0, max_iter=500, class_weight='balanced', random_state=42)),
            ('svc', CalibratedClassifierCV(LinearSVC(C=1.2, random_state=42))),
            ('nb', MultinomialNB(alpha=0.08))
        ],
        voting='soft'
    )
    clf.fit(X_train_vec, y_train)

    # Evaluate on held-out test set
    preds = clf.predict(X_test_vec)
    acc = float(accuracy_score(y_test, preds))
    cm = confusion_matrix(y_test, preds).tolist()
    report = classification_report(
        y_test, preds,
        target_names=["PPE violation", "Unsafe working condition", "Equipment concern", "Fire or smoke observation", "Other incident"],
        output_dict=True,
        zero_division=0
    )

    # Save trained artifacts
    os.makedirs(os.path.dirname(save_model_path), exist_ok=True)
    joblib_model_path = save_model_path.replace(".pt", ".joblib")
    joblib.dump({"vectorizer": vectorizer, "classifier": clf}, joblib_model_path)

    meta = {
        "accuracy": acc,
        "confusion_matrix": cm,
        "report": report,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "num_classes": 5
    }
    joblib.dump(meta, save_meta_path)

    return {
        "test_accuracy": round(acc, 4),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "confusion_matrix": cm
    }

if __name__ == "__main__":
    metrics = train_incident_classifier()
    print("Refined NLP Model Metrics:", metrics)
