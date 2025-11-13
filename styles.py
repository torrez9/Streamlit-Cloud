
def get_custom_css():
    """Retorna estilos CSS personalizados con Font Awesome y Material Icons"""
    return """
    <style>
    /* ========================================================================
       IMPORTACIONES DE FUENTES E ICONOS
       ======================================================================== */
    @import url('https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css');
    @import url('https://fonts.googleapis.com/icon?family=Material+Icons');
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    /* ========================================================================
       VARIABLES CSS
       ======================================================================== */
    :root {
        --primary-color: #00d4ff;
        --secondary-color: #6c5ce7;
        --success-color: #00b894;
        --danger-color: #ff3838;
        --warning-color: #fdcb6e;
        --info-color: #0984e3;
        --dark-bg: #0e1117;
        --card-bg: #1a1d29;
        --text-primary: #ffffff;
        --text-secondary: #a0aec0;
    }
    
    /* ========================================================================
       CONFIGURACIÓN GLOBAL
       ======================================================================== */
    .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        background: linear-gradient(135deg, #0e1117 0%, #1a1d29 100%);
        background-attachment: fixed;
    }
    
    /* ========================================================================
       ANIMACIONES KEYFRAMES
       ======================================================================== */
    @keyframes slideInDown {
        from {
            opacity: 0;
            transform: translateY(-30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }
    
    @keyframes scaleIn {
        from {
            opacity: 0;
            transform: scale(0.9);
        }
        to {
            opacity: 1;
            transform: scale(1);
        }
    }
    
    @keyframes pulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.05); }
    }
    
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    
    @keyframes shimmer {
        0% { background-position: -1000px 0; }
        100% { background-position: 1000px 0; }
    }
    
    @keyframes glow {
        0%, 100% { box-shadow: 0 0 5px rgba(0, 212, 255, 0.5); }
        50% { box-shadow: 0 0 20px rgba(0, 212, 255, 0.8); }
    }
    
    /* ========================================================================
       TIPOGRAFÍA
       ======================================================================== */
    h1 {
        animation: slideInDown 0.8s ease-out;
        background: linear-gradient(90deg, var(--primary-color), var(--secondary-color));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        text-align: center;
        margin-bottom: 1rem;
        letter-spacing: -0.5px;
    }
    
    h2, h3 {
        animation: fadeIn 1s ease-in;
        color: var(--primary-color);
        font-weight: 600;
        margin-top: 1.5rem;
    }
    
    /* ========================================================================
       ICONOS PROFESIONALES
       ======================================================================== */
    .tech-icon {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 50px;
        height: 50px;
        border-radius: 12px;
        background: linear-gradient(135deg, var(--primary-color), var(--secondary-color));
        color: white;
        font-size: 24px;
        box-shadow: 0 4px 15px rgba(0, 212, 255, 0.3);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    
    .tech-icon:hover {
        transform: translateY(-3px) scale(1.05);
        box-shadow: 0 8px 25px rgba(0, 212, 255, 0.5);
        animation: glow 2s infinite;
    }
    
    /* ========================================================================
       MÉTRICAS Y TARJETAS
       ======================================================================== */
    [data-testid="stMetricValue"] {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, var(--primary-color), var(--secondary-color));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: scaleIn 0.6s ease-out;
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 1rem;
        font-weight: 500;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 1.5px;
    }
    
    [data-testid="metric-container"] {
        background: linear-gradient(145deg, #1a1d29, #252937);
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(0, 212, 255, 0.2);
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        animation: fadeIn 0.8s ease-in;
    }
    
    [data-testid="metric-container"]:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 30px rgba(0, 212, 255, 0.4);
        border-color: rgba(0, 212, 255, 0.6);
    }
    
    /* ========================================================================
       BOTONES
       ======================================================================== */
    .stButton > button {
        background: linear-gradient(135deg, var(--primary-color) 0%, var(--secondary-color) 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 4px 15px rgba(0, 212, 255, 0.3);
        cursor: pointer;
        position: relative;
        overflow: hidden;
    }
    
    .stButton > button::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
        transition: left 0.5s;
    }
    
    .stButton > button:hover::before {
        left: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 25px rgba(0, 212, 255, 0.5);
    }
    
    .stButton > button:active {
        transform: translateY(0);
    }
    
    /* ========================================================================
       SIDEBAR
       ======================================================================== */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1d29 0%, #0e1117 100%);
        border-right: 2px solid rgba(0, 212, 255, 0.2);
    }
    
    [data-testid="stSidebar"] h2 {
        color: var(--primary-color);
        text-align: center;
        padding: 1rem 0;
        border-bottom: 2px solid rgba(0, 212, 255, 0.3);
    }
    
    /* ========================================================================
       SLIDERS Y CONTROLES
       ======================================================================== */
    .stSlider > div > div > div {
        background: linear-gradient(90deg, var(--primary-color), var(--secondary-color));
    }
    
    /* ========================================================================
       TABS
       ======================================================================== */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: var(--card-bg);
        border-radius: 8px 8px 0 0;
        padding: 12px 24px;
        border: 1px solid rgba(0, 212, 255, 0.2);
        transition: all 0.3s ease;
        font-weight: 500;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #252937;
        border-color: rgba(0, 212, 255, 0.5);
        transform: translateY(-2px);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, var(--primary-color) 0%, var(--secondary-color) 100%);
        color: white !important;
        border-color: transparent;
    }
    
    /* ========================================================================
       DATAFRAMES
       ======================================================================== */
    [data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid rgba(0, 212, 255, 0.2);
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    }
    
    /* ========================================================================
       ALERTAS
       ======================================================================== */
    .stAlert {
        border-radius: 10px;
        border-left: 4px solid;
        animation: slideInDown 0.5s ease-out;
    }
    
    /* ========================================================================
       PROGRESS BAR
       ======================================================================== */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, var(--primary-color), var(--secondary-color));
    }
    
    /* ========================================================================
       FILE UPLOADER
       ======================================================================== */
    [data-testid="stFileUploader"] {
        border: 2px dashed rgba(0, 212, 255, 0.3);
        border-radius: 12px;
        padding: 2rem;
        background: var(--card-bg);
        transition: all 0.3s ease;
    }
    
    [data-testid="stFileUploader"]:hover {
        border-color: rgba(0, 212, 255, 0.6);
        background: #252937;
    }
    
    /* ========================================================================
       GLASS CARDS (GLASSMORPHISM)
       ======================================================================== */
    .glass-card {
        background: rgba(26, 29, 41, 0.7);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        border: 1px solid rgba(0, 212, 255, 0.2);
        padding: 1.5rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    
    .glass-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 40px rgba(0, 212, 255, 0.3);
        border-color: rgba(0, 212, 255, 0.4);
    }
    
    /* ========================================================================
       SCROLLBAR PERSONALIZADO
       ======================================================================== */
    ::-webkit-scrollbar {
        width: 10px;
        height: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: var(--card-bg);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, var(--primary-color), var(--secondary-color));
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(180deg, var(--secondary-color), var(--primary-color));
    }
    
    /* ========================================================================
       TOOLTIPS Y BADGES
       ======================================================================== */
    .tooltip {
        position: relative;
        display: inline-block;
    }
    
    .tooltip .tooltiptext {
        visibility: hidden;
        background-color: rgba(0, 0, 0, 0.9);
        color: #fff;
        text-align: center;
        border-radius: 6px;
        padding: 5px 10px;
        position: absolute;
        z-index: 1;
        bottom: 125%;
        left: 50%;
        transform: translateX(-50%);
        opacity: 0;
        transition: opacity 0.3s;
    }
    
    .tooltip:hover .tooltiptext {
        visibility: visible;
        opacity: 1;
    }
    
    /* ========================================================================
       BADGES
       ======================================================================== */
    .badge {
        display: inline-block;
        padding: 0.4rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .badge-success {
        background: linear-gradient(135deg, var(--success-color), #00cec9);
        color: white;
    }
    
    .badge-danger {
        background: linear-gradient(135deg, var(--danger-color), #ff6348);
        color: white;
    }
    
    .badge-info {
        background: linear-gradient(135deg, var(--info-color), #74b9ff);
        color: white;
    }
    
    .badge-warning {
        background: linear-gradient(135deg, var(--warning-color), #ffeaa7);
        color: #2d3436;
    }
    
    /* ========================================================================
       LOADING ANIMATION
       ======================================================================== */
    .loading-animation {
        background: linear-gradient(90deg, var(--card-bg) 0%, #252937 50%, var(--card-bg) 100%);
        background-size: 1000px 100%;
        animation: shimmer 2s infinite;
    }
    
    /* ========================================================================
       CODE BLOCKS
       ======================================================================== */
    code {
        background: rgba(255, 255, 255, 0.1);
        padding: 0.2rem 0.5rem;
        border-radius: 4px;
        font-family: 'Courier New', monospace;
        color: var(--primary-color);
    }
    
    /* ========================================================================
       RESPONSIVE DESIGN
       ======================================================================== */
    @media (max-width: 768px) {
        h1 {
            font-size: 2rem;
        }
        
        .tech-icon {
            width: 40px;
            height: 40px;
            font-size: 20px;
        }
        
        .glass-card {
            padding: 1rem;
        }
    }
    </style>
    """
