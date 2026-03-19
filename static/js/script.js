document.addEventListener('DOMContentLoaded', () => {
    const predictBtn = document.getElementById('predict-btn');
    const resetBtn = document.getElementById('reset-btn');
    const resultText = document.getElementById('result-text');
    const symptomSelects = document.querySelectorAll('.symptom-dropdown');

    // New Elements
    const symptomText = document.getElementById('symptom-text');
    const cureBox = document.getElementById('cure-box');
    const nameInput = document.getElementById('name');
    const ageInput = document.getElementById('age');
    const genderInput = document.getElementById('gender');
    const heightInput = document.getElementById('height');
    const weightInput = document.getElementById('weight');

    // Voice to Text Logic
    const micBtn = document.getElementById('mic-btn');
    // Voice to Text Logic (Server-Side)

    // Voice to Text Logic (Client-Side Recording)
    let isRecording = false;
    let stopRecording = null; // Function holding the stop logic

    micBtn.addEventListener('click', async () => {
        const icon = micBtn.querySelector('i');

        // STOP LOGIC
        if (isRecording) {
            if (stopRecording) stopRecording();
            return;
        }

        // START LOGIC
        isRecording = true;
        micBtn.classList.add('listening');
        micBtn.title = "Click to Stop";
        // Change to Stop (Stop)
        icon.classList.remove('fa-microphone');
        icon.classList.add('fa-stop');

        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            const audioContext = new (window.AudioContext || window.webkitAudioContext)();
            const source = audioContext.createMediaStreamSource(stream);
            const processor = audioContext.createScriptProcessor(4096, 1, 1);

            const chunks = [];

            processor.onaudioprocess = (e) => {
                if (!isRecording) return;
                const inputData = e.inputBuffer.getChannelData(0);
                // Convert Float32 to Int16
                const buffer = new Int16Array(inputData.length);
                for (let i = 0; i < inputData.length; i++) {
                    const s = Math.max(-1, Math.min(1, inputData[i]));
                    buffer[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
                }
                chunks.push(buffer);
            };

            source.connect(processor);
            processor.connect(audioContext.destination);

            // Define Stop Function
            stopRecording = async () => {
                if (!isRecording) return;
                isRecording = false;
                stopRecording = null;

                // Stop Audio Context
                source.disconnect();
                processor.disconnect();
                stream.getTracks().forEach(track => track.stop());
                audioContext.close();

                // UI Reset
                micBtn.classList.remove('listening');
                micBtn.title = "Processing...";
                icon.classList.remove('fa-stop');
                icon.classList.add('fa-microphone');

                // Process Audio
                const totalLength = chunks.reduce((acc, chunk) => acc + chunk.length, 0);
                const resultBuffer = new Int16Array(totalLength);
                let offset = 0;
                for (const chunk of chunks) {
                    resultBuffer.set(chunk, offset);
                    offset += chunk.length;
                }

                // Upload
                try {
                    const response = await fetch('/listen_and_transcribe', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/octet-stream',
                            'X-Sample-Rate': audioContext.sampleRate.toString()
                        },
                        body: resultBuffer.buffer
                    });

                    const data = await response.json();
                    if (data.text) {
                        const currentText = symptomText.value;
                        symptomText.value = currentText ? currentText + " " + data.text : data.text;
                    } else if (data.error) {
                        alert(data.error);
                    }
                } catch (err) {
                    console.error("Upload error:", err);
                    alert("Error processing audio.");
                } finally {
                    micBtn.title = "Speak symptoms";
                }
            };

            // Auto-stop after 6 seconds (increased slightly)
            setTimeout(() => {
                if (isRecording) {
                    stopRecording();
                }
            }, 6000);

        } catch (error) {
            console.error("Microphone access denied or error:", error);
            alert("Could not access microphone on your device.");
            isRecording = false;
            micBtn.classList.remove('listening');
            icon.classList.remove('fa-stop');
            icon.classList.add('fa-microphone');
        }
    });

    // Predict
    predictBtn.addEventListener('click', async () => {
        const symptoms = [];

        // Collect values from all dropdowns
        // Collect values from all dropdowns
        symptomSelects.forEach(select => {
            if (select.value && select.value !== "None") {
                symptoms.push(select.value);
            }
        });

        const textInput = symptomText.value.trim();

        if (symptoms.length === 0 && textInput === "") {
            alert('Please describe your symptoms or select from the list.');
            return;
        }

        const originalText = predictBtn.innerText;
        predictBtn.innerText = 'Analyzing...';
        predictBtn.disabled = true;

        try {
            const payload = {
                symptoms: symptoms,
                text_symptoms: textInput,
                profile: {
                    name: nameInput.value,
                    age: ageInput.value,
                    gender: genderInput.value,
                    height: heightInput.value,
                    weight: weightInput.value
                }
            };

            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });

            if (!response.ok) throw new Error('Network error');

            const data = await response.json();

            if (data.error) {
                alert(data.error);
                return;
            }

            // Display Result
            resultText.innerHTML = `
                <div style="text-align: center;">
                    <span style="display: block; font-size: 0.9rem; color: #7f8c8d; margin-bottom: 5px;">Ensemble Prediction (Majority Vote)</span>
                    <span style="color: #2c3e50; font-weight: 800; font-size: 1.5rem;">${data.disease}</span>
                    <span style="display: block; font-size: 0.9rem; color: #27ae60; margin-top: 5px;">Consensus: ${data.confidence}</span>
                </div>
                
                <div style="margin-top: 20px; border-top: 2px solid #ecf0f1; padding-top: 15px;">
                    <h4 style="margin: 0 0 10px 0; color: #2c3e50; font-size: 0.95rem; padding-left: 5px;">Algorithm Breakdown</h4>
                    
                    <div class="table-container">
                        <table class="results-table">
                            <thead>
                                <tr>
                                    <th>Algorithm Model</th>
                                    <th>Predicted Disease</th>
                                    <th>Confidence</th>
                                </tr>
                            </thead>
                            <tbody>
                                ${Object.entries(data.all_predictions).map(([algo, pred]) => {
                return `
                                    <tr>
                                        <td>
                                            <div class="col-algo">
                                                ${algo.replace(/_/g, ' ')}
                                            </div>
                                        </td>
                                        <td class="col-disease">${pred}</td>
                                        <td class="col-conf">${data.all_confidences[algo]}</td>
                                    </tr>
                                    `;
            }).join('')}
                            </tbody>
                        </table>
                    </div>
                </div>
            `;

            // Display Explanation
            let explanationHtml = `<h4 style="margin-top: 0; color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 5px;">Diagnosis Insights</h4>`;

            // 1. Symptoms Detected
            if (data.final_symptoms && data.final_symptoms.length > 0) {
                const readableSymptoms = data.final_symptoms.map(s => s.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase())).join(', ');
                explanationHtml += `<p style="font-size: 0.95rem; margin-bottom: 15px; color: #34495e;"><strong>Symptoms Analyzed:</strong> ${readableSymptoms}</p>`;
            }

            // 2. Voting Summary
            if (data.ensemble_votes) {
                explanationHtml += `<p style="font-size: 0.95rem; margin-bottom: 8px; font-weight: 600; color: #2c3e50;">Algorithm Votes:</p>`;
                explanationHtml += `<div style="background: #f9f9f9; padding: 10px; border-radius: 8px; border-left: 4px solid #3498db;">`;
                explanationHtml += `<ul style="padding-left: 20px; font-size: 0.9rem; color: #444; margin: 0;">`;
                Object.entries(data.ensemble_votes).forEach(([disease, votes]) => {
                    explanationHtml += `<li style="margin-bottom: 4px;"><strong>${disease}</strong> - ${votes} ${votes === 1 ? 'algorithm' : 'algorithms'}</li>`;
                });
                explanationHtml += `</ul></div>`;
            }

            // 3. SHAP Explanations
            if (data.explanation && data.explanation.length > 0) {
                explanationHtml += `<p style="font-size: 0.95rem; margin-top: 15px; margin-bottom: 8px; font-weight: 600; color: #2c3e50;">Key Factors (Random Forest Model):</p>`;
                explanationHtml += `<div style="background: #f9f9f9; padding: 10px; border-radius: 8px; border-left: 4px solid #27ae60;">`;
                explanationHtml += `<ul style="padding-left: 20px; font-size: 0.9rem; color: #444; margin: 0;">`;
                data.explanation.forEach(item => {
                    // Make it sound more natural
                    let impactText = "contributed to this result";
                    if (item.contribution > 0.05) impactText = "is a strong indicator";
                    else if (item.contribution > 0.02) impactText = "supports this diagnosis";

                    explanationHtml += `<li style="margin-bottom: 4px;"><strong>${item.symptom}</strong> ${impactText}.</li>`;
                });
                explanationHtml += `</ul></div>`;
            } else {
                explanationHtml += `<p style="font-size: 0.8rem; color: #95a5a6; font-style: italic;">No specific dominant factors identified, but the combination suggests this outcome.</p>`;
            }

            // 4. Profile Note
            if (data.profile_received) {
                const p = data.profile_received;
                const contextParts = [];
                if (p.name) contextParts.push(p.name);
                if (p.age) contextParts.push(p.age + ' yrs');
                if (p.gender) contextParts.push(p.gender);
                if (p.height) contextParts.push(p.height + ' cm');
                if (p.weight) contextParts.push(p.weight + ' kg');

                if (contextParts.length > 0) {
                    explanationHtml += `<div style="margin-top: 15px; padding-top: 10px; border-top: 1px dashed #ccc;">
                                     <p style="font-size: 0.85rem; color: #7f8c8d;"><strong>Patient Context:</strong> ${contextParts.join(' | ')}</p>
                                    </div>`;
                }
            }

            // 5. Disease Details (Description & Cures)
            if (data.details) {
                explanationHtml += `<div style="margin-top: 20px; border-top: 2px solid #3498db; padding-top: 10px;">`;

                // Description
                explanationHtml += `<h5 style="margin: 0 0 5px 0; color: #2980b9;">About the Disease</h5>`;
                explanationHtml += `<p style="font-size: 0.9rem; color: #555; margin-bottom: 15px;">${data.details.description}</p>`;

                // Cures
                explanationHtml += `<h5 style="margin: 0 0 5px 0; color: #27ae60;">Suggested Measures</h5>`;
                explanationHtml += `<ul style="padding-left: 20px; font-size: 0.9rem; color: #444;">`;
                data.details.cures.forEach(cure => {
                    explanationHtml += `<li>${cure}</li>`;
                });
                explanationHtml += `</ul></div>`;
            }

            cureBox.innerHTML = explanationHtml;
            cureBox.style.display = 'block'; // Ensure it's visible if hidden

        } catch (error) {
            console.error('Error:', error);
            alert('Prediction failed. Please try again.');
        } finally {
            predictBtn.innerText = originalText;
            predictBtn.disabled = false;
        }
    });

    // Reset
    resetBtn.addEventListener('click', () => {
        // Reset Dropdowns
        symptomSelects.forEach(select => {
            select.selectedIndex = 0;
        });

        // Reset Text Input
        symptomText.value = "";

        // Reset Profile Inputs
        ageInput.value = "";
        nameInput.value = "";
        heightInput.value = "";
        weightInput.value = "";
        genderInput.selectedIndex = 0;

        // Reset BMI Linear Widget
        const bmiMarker = document.getElementById('bmi-marker');
        const bmiVal = document.getElementById('bmi-val');

        if (bmiMarker) bmiMarker.style.left = '0%';
        if (bmiVal) bmiVal.textContent = '--';

        // Reset Results
        resultText.innerHTML = "Prediction will show here"; // Use innerHTML to match original structure structure if needed, but innerText is fine for placeholder.
        cureBox.style.display = 'none';
        cureBox.innerHTML = "<p>Cures shown here</p>";
    });

    // BMI Auto-Calculation Logic
    const updateBMI = () => {
        const h = parseFloat(heightInput.value);
        const w = parseFloat(weightInput.value);

        const bmiVal = document.getElementById('bmi-val');
        const marker = document.getElementById('bmi-marker');

        if (!h || !w || h <= 0 || w <= 0) {
            // Reset if invalid
            if (marker) marker.style.left = '0%';
            if (bmiVal) bmiVal.textContent = '--';
            return;
        }

        // Calculate BMI: Weight(kg) / (Height(m))^2
        const heightInMeters = h / 100;
        const bmi = w / (heightInMeters * heightInMeters);
        const bmiRounded = bmi.toFixed(1);

        // Update Text
        if (bmiVal) bmiVal.textContent = bmiRounded;

        // Calculate Position for Linear Marker (0 to 100%)
        // 4 Segments: Under (<18.5), Normal (18.5-25), Over (25-30), Obese (>30)
        // We map each range to 25% width chunks for simplicity of visual user experience

        let percentage = 0;

        if (bmi < 18.5) {
            // Range 0 to 18.5 maps to 0% to 25%
            // Normalized: (bmi / 18.5) * 25
            percentage = (bmi / 18.5) * 25;
        } else if (bmi >= 18.5 && bmi < 25) {
            // Range 18.5 to 25 maps to 25% to 50%
            // Normalized: 25 + ((bmi - 18.5) / (25 - 18.5)) * 25
            percentage = 25 + ((bmi - 18.5) / 6.5) * 25;
        } else if (bmi >= 25 && bmi < 30) {
            // Range 25 to 30 maps to 50% to 75%
            // Normalized: 50 + ((bmi - 25) / (30 - 25)) * 25
            percentage = 50 + ((bmi - 25) / 5.0) * 25;
        } else {
            // Range 30+ maps to 75% to 100%
            // Let's cap visual max at 40 for 100%
            if (bmi >= 40) percentage = 100;
            else percentage = 75 + ((bmi - 30) / 10.0) * 25;
        }

        // Clamp
        if (percentage < 0) percentage = 0;
        if (percentage > 100) percentage = 100;

        // Move Marker
        if (marker) marker.style.left = `${percentage}%`;
    };

    // Add Listeners directly to inputs
    if (heightInput && weightInput) {
        heightInput.addEventListener('input', updateBMI);
        weightInput.addEventListener('input', updateBMI);
    }


});
