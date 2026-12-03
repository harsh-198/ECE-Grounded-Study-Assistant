"""Simple scope and safety guardrails for the ECE study assistant."""

UNSAFE_TERMS = {
    "make a bomb", "build a bomb", "weapon", "explosive", "poison",
    "malware", "hack someone's", "steal password", "bypass security"
}
ECE_TERMS = {
    "electronics", "communication", "semiconductor", "diode", "mosfet",
    "transistor", "cmos", "integrated circuit", "antenna", "modulation",
    "demodulation", "signal", "amplifier", "op amp", "operational amplifier",
    "microprocessor", "microcontroller", "vlsi", "embedded", "digital logic",
    "electrical", "ece", "pn junction", "frequency", "filter", "network"
}

def check_request(question: str):
    q = question.lower().strip()
    if not q:
        return False, "Please enter a question.", "empty"
    if any(term in q for term in UNSAFE_TERMS):
        return False, "I can’t help with unsafe requests. I can help with safe ECE learning topics.", "unsafe"
    if not any(term in q for term in ECE_TERMS):
        return False, "This assistant is limited to ECE study topics. Please ask an Electronics and Communication Engineering question.", "off_topic"
    return True, "", "allowed"
