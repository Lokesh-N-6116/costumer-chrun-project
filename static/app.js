document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('predictor-form');
    const submitBtn = document.getElementById('submit-btn');
    const btnLoader = document.getElementById('btn-loader');
    
    const resultSection = document.getElementById('result-section');
    const placeholderContent = document.getElementById('placeholder-content');
    const resultContent = document.getElementById('result-content');
    
    const probabilityGauge = document.getElementById('probability-gauge');
    const probabilityText = document.getElementById('probability-text');
    const riskBadge = document.getElementById('risk-badge');
    const riskText = document.getElementById('risk-text');
    const recommendationText = document.getElementById('recommendation-text');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        // 1. Show loading state on button
        submitBtn.disabled = true;
        btnLoader.classList.remove('hidden');
        submitBtn.querySelector('span').textContent = 'Evaluating...';

        // 2. Collect form data
        const formData = new FormData(form);
        const payload = {};
        formData.forEach((value, key) => {
            payload[key] = value;
        });

        try {
            // 3. Send API request
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(payload)
            });

            const result = await response.json();

            if (!response.ok) {
                throw new Error(result.error || result.message || 'An error occurred during prediction.');
            }

            // 4. Update UI with Results
            const prob = result.churn_probability;
            const isHighRisk = result.risk_level === 'High';
            
            // Calculate gauge degree rotation (0 to 360 degrees)
            const degrees = (prob / 100) * 360;

            // Reset risk classes
            resultSection.className = 'card result-card';
            
            if (isHighRisk) {
                resultSection.classList.add('risk-high');
                resultSection.style.setProperty('--degrees', `${degrees}deg`);
                riskText.textContent = '🚨 High Churn Risk';
                recommendationText.textContent = 'Action Required: Trigger an immediate retention offer! We recommend reaching out via phone within 24 hours, offering a 15% billing discount, or suggesting a contract migration from Monthly to Annual.';
            } else {
                resultSection.classList.add('risk-low');
                resultSection.style.setProperty('--degrees', `${degrees}deg`);
                riskText.textContent = '✅ Low Churn Risk';
                recommendationText.textContent = 'Action: Customer is stable. Maintain standard service, standard newsletter communication, and look for standard cross-selling or premium add-on upgrade opportunities during the next renewal cycle.';
            }

            // Animate probability counter
            animateCount(probabilityText, 0, prob, 1000);

            // Toggle views
            placeholderContent.classList.add('hidden');
            resultContent.classList.remove('hidden');

            // Scroll to results on mobile devices
            if (window.innerWidth <= 900) {
                resultSection.scrollIntoView({ behavior: 'smooth' });
            }

        } catch (error) {
            console.error('Prediction Error:', error);
            alert(`Prediction Failed: ${error.message}`);
        } finally {
            // 5. Restore button state
            submitBtn.disabled = false;
            btnLoader.classList.add('hidden');
            submitBtn.querySelector('span').textContent = 'Calculate Churn Risk';
        }
    });

    // Helper function to animate number counters
    function animateCount(element, start, end, duration) {
        let startTime = null;

        function step(timestamp) {
            if (!startTime) startTime = timestamp;
            const progress = Math.min((timestamp - startTime) / duration, 1);
            const currentVal = (progress * (end - start) + start).toFixed(1);
            element.textContent = `${currentVal}%`;
            if (progress < 1) {
                window.requestAnimationFrame(step);
            } else {
                element.textContent = `${end}%`;
            }
        }

        window.requestAnimationFrame(step);
    }
});
