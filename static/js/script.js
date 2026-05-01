// House Price Prediction JavaScript

document.addEventListener('DOMContentLoaded', function() {
    const form = document.getElementById('predictionForm');
    const resultsDiv = document.getElementById('results');
    const loadingDiv = document.getElementById('loading');
    const errorDiv = document.getElementById('error');
    const welcomeDiv = document.getElementById('welcome');
    const errorMessage = document.getElementById('errorMessage');

    // Handle form submission
    form.addEventListener('submit', function(e) {
        e.preventDefault();
        
        // Show loading state
        showLoading();
        
        // Get form data
        const formData = new FormData(form);
        const data = {};
        for (let [key, value] of formData.entries()) {
            data[key] = value;
        }
        
        // Send prediction request
        fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(data)
        })
        .then(response => response.json())
        .then(data => {
            if (data.error) {
                showError(data.error);
            } else {
                showResults(data);
            }
        })
        .catch(error => {
            showError('Network error: ' + error.message);
        });
    });

    // Show loading state
    function showLoading() {
        loadingDiv.classList.remove('d-none');
        resultsDiv.classList.add('d-none');
        errorDiv.classList.add('d-none');
        welcomeDiv.classList.add('d-none');
    }

    // Show results
    function showResults(data) {
        loadingDiv.classList.add('d-none');
        errorDiv.classList.add('d-none');
        welcomeDiv.classList.add('d-none');
        resultsDiv.classList.remove('d-none');
        
        // Update price displays
        document.getElementById('averagePrice').textContent = data.formatted_average;
        document.getElementById('lrPrice').textContent = data.formatted_predictions['Linear Regression'];
        document.getElementById('rfPrice').textContent = data.formatted_predictions['Random Forest'];
        document.getElementById('gbPrice').textContent = data.formatted_predictions['Gradient Boosting'];
        
        // Add animation
        resultsDiv.classList.add('fade-in');
        
        // Remove animation class after it completes
        setTimeout(() => {
            resultsDiv.classList.remove('fade-in');
        }, 500);
    }

    // Show error
    function showError(message) {
        loadingDiv.classList.add('d-none');
        resultsDiv.classList.add('d-none');
        welcomeDiv.classList.add('d-none');
        errorDiv.classList.remove('d-none');
        errorMessage.textContent = message;
    }

    // Real-time validation
    const inputs = form.querySelectorAll('input, select');
    inputs.forEach(input => {
        input.addEventListener('blur', function() {
            validateInput(this);
        });
        
        input.addEventListener('input', function() {
            clearError(this);
        });
    });

    // Input validation
    function validateInput(input) {
        const value = input.value;
        const min = input.min;
        const max = input.max;
        
        if (value === '') {
            showErrorForInput(input, 'This field is required');
            return false;
        }
        
        if (min && parseFloat(value) < parseFloat(min)) {
            showErrorForInput(input, `Value must be at least ₹{min}`);
            return false;
        }
        
        if (max && parseFloat(value) > parseFloat(max)) {
            showErrorForInput(input, `Value must be at most ₹{max}`);
            return false;
        }
        
        clearError(input);
        return true;
    }

    // Show error for specific input
    function showErrorForInput(input, message) {
        clearError(input);
        input.classList.add('is-invalid');
        
        const errorDiv = document.createElement('div');
        errorDiv.className = 'invalid-feedback';
        errorDiv.textContent = message;
        input.parentNode.appendChild(errorDiv);
    }

    // Clear error for input
    function clearError(input) {
        input.classList.remove('is-invalid');
        const errorFeedback = input.parentNode.querySelector('.invalid-feedback');
        if (errorFeedback) {
            errorFeedback.remove();
        }
    }

    // Add tooltips to form elements
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });

    // Year validation (built vs renovated)
    const yrBuiltInput = document.getElementById('yr_built');
    const yrRenovatedInput = document.getElementById('yr_renovated');
    
    yrBuiltInput.addEventListener('change', function() {
        if (parseInt(yrRenovatedInput.value) < parseInt(this.value) && yrRenovatedInput.value !== '0') {
            showErrorForInput(yrRenovatedInput, 'Renovation year cannot be before build year');
        }
    });
    
    yrRenovatedInput.addEventListener('change', function() {
        if (this.value !== '0' && parseInt(this.value) < parseInt(yrBuiltInput.value)) {
            showErrorForInput(this, 'Renovation year cannot be before build year');
        }
    });

    // Auto-calculate above ground area
    const sqftLivingInput = document.getElementById('sqft_living');
    const sqftBasementInput = document.getElementById('sqft_basement');
    const sqftAboveInput = document.getElementById('sqft_above');
    
    function updateAboveGround() {
        const living = parseFloat(sqftLivingInput.value) || 0;
        const basement = parseFloat(sqftBasementInput.value) || 0;
        if (living >= basement) {
            sqftAboveInput.value = living - basement;
        }
    }
    
    sqftLivingInput.addEventListener('input', updateAboveGround);
    sqftBasementInput.addEventListener('input', updateAboveGround);

    // Add input suggestions
    const bedroomsInput = document.getElementById('bedrooms');
    bedroomsInput.addEventListener('focus', function() {
        if (!this.hasAttribute('data-tooltip-added')) {
            this.setAttribute('data-bs-toggle', 'tooltip');
            this.setAttribute('data-bs-placement', 'top');
            this.setAttribute('title', 'Typical range: 1-6 bedrooms');
            this.setAttribute('data-tooltip-added', 'true');
            new bootstrap.Tooltip(this);
        }
    });

    const bathroomsInput = document.getElementById('bathrooms');
    bathroomsInput.addEventListener('focus', function() {
        if (!this.hasAttribute('data-tooltip-added')) {
            this.setAttribute('data-bs-toggle', 'tooltip');
            this.setAttribute('data-bs-placement', 'top');
            this.setAttribute('title', 'Common values: 1, 1.5, 2, 2.5, 3, 3.5, 4+');
            this.setAttribute('data-tooltip-added', 'true');
            new bootstrap.Tooltip(this);
        }
    });

    // Model information loading
    fetch('/model_info')
    .then(response => response.json())
    .then(data => {
        console.log('Loaded models:', data);
        document.querySelector('.model-status').innerHTML = '<i class="fas fa-check-circle me-1"></i>Models Ready';
    })
    .catch(error => {
        console.error('Error loading model info:', error);
        document.querySelector('.model-status').innerHTML = '<i class="fas fa-exclamation-circle me-1"></i>Models Loading...';
    });

    // Add keyboard shortcuts
    document.addEventListener('keydown', function(e) {
        // Ctrl+Enter to submit form
        if (e.ctrlKey && e.key === 'Enter') {
            e.preventDefault();
            form.dispatchEvent(new Event('submit'));
        }
        
        // Escape to clear results
        if (e.key === 'Escape') {
            resultsDiv.classList.add('d-none');
            errorDiv.classList.add('d-none');
            welcomeDiv.classList.remove('d-none');
        }
    });

    // Form reset functionality
    const resetButton = document.createElement('button');
    resetButton.type = 'button';
    resetButton.className = 'btn btn-outline-secondary mt-3 w-100';
    resetButton.innerHTML = '<i class="fas fa-redo me-2"></i>Reset Form';
    resetButton.addEventListener('click', function() {
        form.reset();
        resultsDiv.classList.add('d-none');
        errorDiv.classList.add('d-none');
        welcomeDiv.classList.remove('d-none');
        
        // Clear all validation errors
        inputs.forEach(input => {
            clearError(input);
        });
    });
    
    form.appendChild(resetButton);
});