<!-- Page 1 -->

Vol.:(0123456789) Journal of Civil Structural Health Monitoring (2025) 15:3321–3343 https://doi.org/10.1007/s13349-025-00992-0

123 ORIGINAL PAPER

## Modal analysis of flexible photovoltaic support system using

## multi‑source data

Mingfeng Huang1,2  · Chen Yang1

- Kang Cai1,2 · Xianzhe Li1

- Qiushuang Lin3

- Yiqing Ni4,5

Received: 23 March 2025 / Accepted: 29 June 2025 / Published online: 11 July 2025 © Springer-Verlag GmbH Germany, part of Springer Nature 2025

Abstract Flexible photovoltaic (PV) support systems have low stiffness, low damping, and may suffer from aerodynamic instability, especially fluttering, under wind loads. Reliable structural modal parameters are essential for studying aerodynamic instabil ity. While some study investigated the low-order modal parameters of flexible PV supports, high-order modal parameters from field-measurement remain scare. This study conducts a comprehensive field modal testing on flexible PV support structure, integrating motion adaptive vision-based measurement and velocity sensor measurement. Subsequent modal identification method combines the variational mode decomposition (VMD), smoothed energy separation algorithm, half-cycle energy operator, and VMD-based mode shape identification method. Based on the proposed field modal testing and modal param eter identification method, the high-order modal parameters of flexible PV support structure are identified in the first time. The identified frequencies are further utilized to update the finite element (FE) model through particle swarm optimization with the cable tension reduction, column modeling, and the metal frames of the PV panels as the update parameters. The FE model updating significantly reduced the discrepancy in modal frequencies between the FE and the field-measurements. Moreover, the mode shapes from the updated FE model and the field measurements are highly consistent. Therefore, such field modal testing and mode identification method can accurately identify the high-order modal frequencies, damping ratios and spatial mode shapes of the flexible PV support structure.

Keywords Flexible photovoltaic support system · Modal parameter identification · Field measurement · Model updating · Vision-based measurement

\* Mingfeng Huang mfhuang@zju.edu.cn Chen Yang yangchenhhhh@gmail.com Kang Cai kangc\_hk@163.com Xianzhe Li xianzhe@zju.edu.cn Qiushuang Lin linqs@xynu.edu.cn Yiqing Ni ceyqni@polyu.edu.hk

1 College of Civil Engineering and Architecture, Guangxi University, Nanning 530004, People’s Republic of China 2 School of Civil Engineering and Architecture, Zhejiang University, Hangzhou 310058, People’s Republic of China 3 College of Architecture and Civil Engineering, Xinyang Normal University, Xinyang 464000, Henan, People’s Republic of China 4 Department of Civil and Environmental Engineering, The Hong Kong Polytechnic University, Hung Hom, Kowloon, Hong Kong Special Administrative Region, People’s Republic of China 5 Hong Kong Branch of the National Engineering Research Center On Rail Transit Electrification and Automation, Hung Hom, Kowloon, Hong Kong Special Administrative Region, People’s Republic of China

<!-- Image omitted -->


<!-- Page 2 -->

3322 Journal of Civil Structural Health Monitoring (2025) 15:3321–3343

123 1 Introduction

In order to deal with the challenges of climate change and to meet rapidly growing energy demand, solar energy, as a clean and safe renewable energy source, has been widely used for power generation in recent years. However, with the boom in solar power plants, flatten terrain are rapidly being taken up. This has led to an interest in flexible pho tovoltaic (PV) support systems because of their ability to adapt to complex environments such as deserts, moun tains, fishponds and sewage treatment plants. Despite these advantages, the inherent low stiffness and low damping characteristics of cable-supported systems render them highly susceptible to wind-induced vibrations. Previous studies on the aeroelastic behavior of flexible PV support structures have revealed that critical wind speeds are low and cables may suddenly collapse due to intensive vibra tion \[1–5\]. Furthermore, He et al. \[6\] observed flexible PV support fluttering in the aeroelastic tunnel testing, which was mainly torsional and vertically coupled. These find ings underscore the high susceptibility of flexible PV sup port structures to flutter instability. The damping of flexible PV support structure is crucial in determining whether its vibration will diverge and lead to flutter. However, current PV design codes do not specify damping ratios for flexible PV supports, and there is a notable lack of field studies providing accurate identifica tion. Kang \[7\] approximated the damping ratio to be 0.02 according to the steel structure codes for aeroelastic tun nel testing, this value remains empirically unvalidated. Xu et al. \[8\] discovered through wind tunnel testing that aero dynamic damping decreases with increasing wind speed, and negative aerodynamic damping may occur at high wind speeds. However, the mechanical damping remains unspecified. Bao et al. \[9\] measured the first three order modal parameters of a solar tracker, but the modal char acteristics of solar trackers are notably differ from those of flexible PV support. Lei \[10\] conducted field testing on large-span flexible PV supports, obtaining only the verti cal bending modal damping ratio and frequency. Further more, He et al. \[6\] observed that torsional vibrations in flexible PV supports are greater than vertical vibrations during aeroelastic testing, highlighting the importance of torsional modal parameters in the study of flexible PV support structures. Therefore, more comprehensive field modal testing of flexible PV support structures is neces sary to obtain other high-order modal characteristics. There is a strong interest in developing signal process ing techniques for the identification of modal parameters, particularly those applicable to Operational Modal Analy sis (OMA), which enables extracting dynamic characteris tics of structures under ambient or operational excitation without the need for artificial input forces. Several meth ods have been proposed, such as the Hilbert–Huang trans form (HHT) \[11\] and empirical wavelet transform (EWT) \[12\]. However, HHT requires empirical mode decomposi tion (EMD) \[13, 14\] as the first step, which bring in mode mixing, end effect and spurious mode. Besides, the EWT struggles to adaptively divide structural response spec trum with low signal-to-noise ratios. To deal with these problems, the variational mode decomposition (VMD) \[15\] was proposed, which can decompose the noisy mixed signal into several independent modal components. After obtaining single-frequency component, modal parameter identification becomes the next vital step. The Hilbert transform (HT) method is used to identify the instantane ous frequency and amplitude, but the accuracy of the iden tification is affected by end effects \[16\]. To solve the HT method’s end effect, algorithms such as Discrete Energy Separation Algorithm (DESA) have been proposed with higher robustness \[17\]. As for damping identification, the half-cycle energy operator (HCEO) \[18\] has higher accuracy and stability compared to the conventional HT. Combining these advantages, Cai et al. \[19, 20\] proposed a VMD-SH method that integrates mode decomposition, frequency identification and damping ratio identifica tion, which is adopted in this study for modal parameter identification. Mode shape identification is crucial to understanding the dynamic behavior of structures \[21, 22\], and several methods have been developed to achieve this. Phase-based techniques, which amplify small motions in video, have been successfully applied under laboratory conditions. Chen et al. \[23\] identified mode shapes of cantilever beams and pipes using high-speed video and motion amplifica tion, while Sarrafi et al. \[24\] extracted the mode shapes of a 2.3-m-long wind turbine blade. Despite these advances, phase-based techniques are sensitive to environmental con ditions and are not applicable to large-amplitude vibrations making measurements outdoors impossible. Non-contact sensor-based methods provide an alternative for capturing the structural response. Ji and Chang \[25\] identified the first two modes of a cable and reconstructed the spatial and temporal response using stereo vision and wavelet trans forms. However, this method can only recognize linear structures. Feng and Feng \[26\] developed a vision-based displacement sensor that can measure multiple points simultaneously and reconstruct the first three mode shapes of a building structure. However, viability has only been demonstrated in a laboratory setting. Bagheri et al. \[27\] applied VMD to process acceleration signals to identified the first two modes of a pedestrian bridge, which illustrates the applicability of the VMD method for outdoor testing. In this article, the VMD method is employed to identify the spatial mode shapes of flexible PV support structures


<!-- Page 3 -->

Journal of Civil Structural Health Monitoring (2025) 15:3321–3343 3323

123 from multi-source data, thereby expanding the scope of VMD application. Finite element (FE) model laid groundwork for wind induced response calculation and structural safety design optimization. However, currently there is no standard FE modeling approach for flexible PV supports. Wang et al. \[28\], Xie and Fan \[29\] developed multi-span PV supports FE model applying simulated wind loads to study the effects of fluctuating wind on flexible PV support; while Xu et al. \[8\] and Chen et al. \[30\] developed single-span flexible PV supports to obtain the modal parameters for aeroelastic test model. Xu et al. \[8\] and Song \[31\] developed FE model without columns to calculate wind vibration coefficient under simulated wind load and conduct numerical para metric to investigate the impact on wind-induced vibration; while Li et al. \[32\] developed FE model with columns to study the distribution law of wind vibration coefficient. Such modeling differences can introduce systematic uncertainties in the uncalibrated FE model, leading to errors in the pre diction of dynamic properties. Therefore, it is significant to conduct the updating of the FE model based on field meas urement of flexible PV support structures. The contributions of this paper are as follows. A compre hensive field modal testing of the flexible PV support struc ture is conducted, obtaining its high-order modal parameters in the first time from vision-based and sensor-based meas urements using the proposed modal parameter identification method. Furthermore, an updated FE model was developed, incorporating three main modeling factors, to achieve a real istic FE modeling approach. The remainder of this paper is organized as follows. Section 2 presents the flexible PV support structure sys tem, FE modeling and field test program, which combine vision-based and sensors measurement. Section 3 details the high-order modal identification method, integrating multi source data with VMD algorithms. Section 4 identifies the modal frequencies, damping ratios and mode shapes using the proposed method, and then the FE model updating is performed based on field-measured results considering three main modeling parameters. The article ends with the con clusions drawn from the testing that summarized the key findings of this paper.

### 2  Field testing

Previous field testing on flexible PV support structures have primarily focus on obtaining first-order vertical bend ing modal frequency and damping ratio, largely due to the difficulties in exciting high-order mode and the limita tions of measurement equipment \[10\]. There is a lack of field-measured high-order modal parameters to support the wind-induced vibration study on flexible PV supports. To address this issue, the field modal testing combines artificial and ambient excitation, obtaining multi-source data from vision-based and sensor measurements. For the first time, high-order modal data of the flexible PV support structure are identified. This section first introduces the flexible PV support and the preliminary FE model. Subsequently, based on the preliminary FE analysis result, a field test scheme tailored to the flexible PV support is developed, detailing the excitation point arrangement, excitation mode, sensor type, and sensor layout. The flexible PV support structure consists of a concrete foundation, support column, diagonal cable, support cable, and the PV modules fixed to the support cables through metal clamp fixing, as shown in Fig. 1a. The structure tested in this study is located in the 100 MW agricultural PV project in Yiyuan County, Shandong Province, as shown in Fig. 1b. Each PV module measures 2172 mm × 1303 mm×35 mm with a 26 mm inter-module spacing at a tilt angle of 15°. The span between the columns is 21.9 m. Two support-cables, each with a diameter of 16 mm and an ini tial tension of 60 kN, connect the ends of the span. 16 PV modules are mounted on the support-cable secured by metal clamp fixings. The support columns, made of Q345 steel, stand 3.5 m high, and are fixed to concrete foundations. The diagonal cables are anchored to the concrete foundations and connected to the top of the support columns. This configura tion balance the initial tension of the support-cables and to ensure that the columns remain stable. The FE model was modeled using ANSYS APDL soft ware as shown in Fig. 2. The cable is modeled as LINK180 with an initial tension of 60 kN applied and large displace ment effect is turned on and dead weight is considered. The cable has a Young's modulus of 1.95 × 1011 Pa, a density of 7850 kg/m3 and a Poisson's ratio of 0.3. The PV module is represented by SHELL181, with a Young's modulus of 7.2 × 109 Pa, a density of 304.25 kg/m3 , and a Poisson's ratio of 0.33. The steel support columns are represented by the BEAM188 element, which contains axial and bending stiff nesses. The bottoms of columns were fixed to concrete pile foundations, so the bottoms of the columns were constrained in all degrees of freedom in the FE model. The columns have a Young's modulus of 2.06 × 1011 Pa, a density of 7850 kg/ m3 and a Poisson's ratio of 0.3. In the initial state, the cables and the PV panels are in a horizontal position and initial strain is defined on the cables. As the system is subjected to its own weight and that of the PV panels, the geometry of support-cables adjusts to achieve force equalization, resulting in changes to strains and stresses. In the APDL software, the material properties and geometric coordinates of the elements are defined along with the initial strain of the support-cable. Fixed constraints are applied at the bottom of the column. The solution is solved by enabling the large deformation setting and gravity effect,


<!-- Page 4 -->

3324 Journal of Civil Structural Health Monitoring (2025) 15:3321–3343

123 and selecting nonlinear analysis. The deformed node coordi nates and strains obtained from this process serve as the new coordinates and strains at the end of the single step. Mid span deflection results are evaluated, and if convergence criteria are not met, the coordinates are iteratively adjusted until equilibrium is reached. This iterative “shape-finding” process continues until the cable geometry aligns with the equilibrium configuration, ensuring that the FE model accu rately reflects the initial state of the structure. Figure 3 presents the first four mode shapes obtained from the FE model. The first-order mode is a half-wave vertical bending mode with the maximum displacement occurring at the mid-span. The second-order mode is a first-order tor sional mode with maximum displacements occurring at the front and rear ends of the mid-span PV panels. The third order mode is a full-wave vertical bending mode with the maximum displacement occurring at the quarter-span PV panels. The fourth-order mode is the second-order torsional mode with maximum displacements occurring at the front and rear ends of the quarter-span PV panels. And the first four orders of modal frequencies derived from FE analysis are 1.69 Hz, 2.20 Hz, 3.08 Hz, and 4.24 Hz. The selection of the optimal excitation point loca tion is guided by the FE analysis results. The theoretical Fig. 1  Flexible PV support structure

<!-- Image omitted -->

<!-- Image omitted -->


<!-- Page 5 -->

Journal of Civil Structural Health Monitoring (2025) 15:3321–3343 3325

123 optimum location corresponds to the maximum value of the mode shape profile. For half-wave vertical bending and first-order torsional modes, the mid-span location is chosen as the excitation point. For full-wave vertical bending and second-order torsional modes, the quarter span and three-quarter-span positions were considered optimal. Vertical bending modes are excited by applying a vertical harmonic load at the center of the PV mod ule, whereas torsional modes require synchronized har monic loads in the opposite direction at the front and rear edges of the PV module. To apply artificial exci tation, we employed a manual multi-point synchronized pushing approach, where several operators rhythmically pushed and pulled the photovoltaic panels in coordination to generate harmonic loads. The excitation frequencies were selected based on the FE modal analysis results, and the applied force amplitude was approximately 200 N, roughly equivalent to the pushing force exerted by an adult. We deliberately avoided using electro-dynamic shakers, as their attachment and operation could sig nificantly alter the structure’s modal characteristics, potentially affecting the accuracy of the modal identi fication. During the field testing, it was found that the second-order torsional mode is challenging to excite arti ficially. To address this, the ambient wind excitation was employed as supplementary method. The general sensors selection guideline is to use ampli tude sensors to pick up low-frequency signals, velocity sensors in the middle ranges, and accelerometers at higher frequencies \[33\]. This test integrates two complementary measurement modalities: (1) A vision-based measurement system employing Baumer VCXU-53C CMOS camera sampling at 30 frames per second, with paper markers posi tioned on PV modules as a measurement targets, as shown in Fig. 4a. The paper marker was attached to the structure using a piece of cardboard to ensure rigid connection. This rigid attachment minimizes the influence of wind on the meas urements. (2) EY521V magneto-electric velocity sensors with frequency range from 1 to 100 Hz sampled at 50 Hz, as shown in Fig. 4b. The instrument and its main technical parameters are shown in Table 1. Sensor placement followed key principles: avoiding the stationing points of the target mode shapes, ensuring com prehensive structural representation, and effectively captur ing the mode shapes. For the first-order mode, the camera and paper markers are arranged as shown in Fig. 5a. The distribution of three measurement points is centralized and does not fully reflect the entire structure, primarily due to the restricted camera placement. The flexible PV structure is on a hillside, where the inclined terrain and the short spacing between rows of the PV support structure limit the available space for camera positioning. For the second-order mode, the camera and paper markers are arranged as shown in Fig. 5b. The paper markers are arranged both along the span wise and vertical spanwise directions to effectively record the spatial shape of the mode. Four velocity sensors were used for the third- and fourth-order modal tests due to the low and weak vibration energy of the target modal compo nents, which require higher resolution sensors to record the signals, whether they are artificially excited or wind-excited. Fig. 2  FE model of the PV support structure

Fig. 3  The first four mode shapes of the PV support structure

<!-- Image omitted -->

<!-- Image omitted -->


<!-- Page 6 -->

3326 Journal of Civil Structural Health Monitoring (2025) 15:3321–3343

123 The velocity sensors arrangement for the third- and fourth order mode tests is shown in Fig. 5c. The test conditions are summarized in Table 2.

### 3  Methodology

The complete identification process is shown in Fig. 6. This method identifies mode parameters and spatial mode Fig. 4  Connection of the paper markers and velocity sensors to the PV support structure

Table 1  Test instruments and their main technical parameters Instruments Model Technical parameters

CMOS camera

Baumer VCXU-53C Camera chip: PYTHON5000 Maximum resolution: 2592×2048 Pixel size: 4.8 μm Chroma: RGB

Lens

Computar V3528-MPY Focal length: 35 mm Relative aperture: F=1:2.8 Variable aperture range: 2.8~16 TV distortion: 0.1%

Paper marker /

Velocity sensor

EY521V Sensitivity: 5.71 m/s resolution: 4× ­10–7 m/s frequency range: 0.5~100 Hz Maximum speed: 0.3 m/s

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->


<!-- Page 7 -->

Journal of Civil Structural Health Monitoring (2025) 15:3321–3343 3327

123 shapes from a recorded video or multiple sensors. In this workflow, motion adaptive vision-based vibration meas urement (M-DAVIM) \[34\] is used to remove the noise caused by camera self-oscillation and correct the blurred markers to obtain a clean displacement signal. At the same time, the velocity signal is directly analyzed. The denoised signals from both sources were then decomposed into sin gle-mode components using the VMD method. Then the free decay response of decomposed component is obtained by employing the natural excitation technology (NExT) \[11, 35\]. Finally, the natural frequencies were extracted using the Smoothed Discrete Energy Separation Algorithm (SDESA) \[17\] and the damping ratios were extracted via the HCEO \[18\]. While a single measurement point can only identify the natural frequency and damping ratio, multiple measurement points can be processed iteratively to extract the mode shapes. Each step is described in detail in the following subsections. Fig. 5  Sensor placements

Table 2  Summary of the test cases

Test cases Target mode Excitation method Sensor type Placement method Test duration

1 First-mode: half-wave vertical bending 1/2 span, vertical harmonic loads Vison-based measurement Figure 5a 5 min

2 Second-mode: first-order torsion 1/2 span, vertical synchronized opposite-direction harmonic loads Vison-based measurement Figure 5b 5 min

3 Third-mode: full-wave vertical bending 1/4 and 3/4 span, vertical syn chronized opposite-direction harmonic loads Velocity sensor Figure 5c 5 min

4 Fourth-mode: second-order tor sion Wind excitation Velocity sensor Figure 5c 120 min

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->


<!-- Page 8 -->

3328 Journal of Civil Structural Health Monitoring (2025) 15:3321–3343

123 3.1  Vibration signals acquisition

This section focuses on extracting denoised vibration sig nals, defined as vibration signals with measurement errors removed due to camera vibration and target point recog nition, from recorded video using vision-based measure ments. Nowadays, vision-based measurement methods have emerged as a powerful tool for non-contact measure ments \[36–39\]. However, challenges in outdoors such as low image resolution, lighting variability, and long measurement distances can affect the accuracy of vision-based systems \[34\]. Deep learning-based techniques and super-resolution algorithms improved the reliability of the vision-based measurements in outdoor environments. Huang combined Convolutional Neural Networks (CNN) and Generative Adversarial Networks (GNN) and integrated them into Deep Learning Based Visual Enhancement Technique (DAVIM) to further develop vision-based vibration measurements and enable displacement measurements in harsh environments \[40\]. However, the signals measured by this method in out door environments will contain the camera self-vibration. M-DAVIM \[34\] integrates feature enhancement technique based on CNN and target coordinate correction technique in time and frequency domains, which can solve the problems of target rotation, image blurring, camera vibration, and light change, and obtain high quality displacement signal. The framework includes the following key steps.

3.1.1  Camera calibration and coordinate reconstruction

Calibration establishes a mapping relationship between the image coordinate system and the real-world coordinate sys tem. Because of the large number of vision-based measure ment points and distributions between various image planes, combined with much practical difficulty positioning the calibration boards around high structures, scale factor (SF) method was used. This method defines the SF as the ratio of the known physical length of the target d0 to the correspond ing number of pixels in the image np \[41\]:

Real-world displacement (Dt) is computed as:

Here, \[ x0, y0 \]T and \[ xt, yt \]T are the pixel coordinates of the target at the initial and the subsequent moments. Parametric studies reveal that camera tilt angles within 0°–20° induce less than one pixel measurement error \[42\]. For flexible PV mount structures, d0 can be defined as the size of the PV module near the paper marker, and np is the number of pixels occupied by the PV module in the video. Both the torsional and vertical bending modes manifest primarily as verti cal displacements along the front and rear edges of the PV panels where paper markers are attached. The displacement magnitude in the vertical direction is small. This limited vertical motion ensures that the paper marker remain essen tially within the same imaging plane during each test case. Therefore, within a single test case, variations in the SF can be considered negligible.

3.1.2  Object tracking and subpixel accuracy

Template matching is a simple and computationally inex pensive method for object tracking. The correlation coef ficient c quantifies the similarity that existed between the SF = (1) do

np .

Dt = (2) \[ Xt Yt \] = SF ⋅ (\[ xt yt \] − \[ x0 y0 \]) . Fig. 6  Workflow of the pro posed modal data identification method

<!-- Image omitted -->


<!-- Page 9 -->

Journal of Civil Structural Health Monitoring (2025) 15:3321–3343 3329

123 given template and the corresponding region in the image, as expressed in Eq. (3):

where (i, j) represents the coordinates of the template's upper-left corner, f(x, y) is the value of a pixel at (x, y) within the given template, and rt (x, y) is the pixel value at (x, y) in the tth image frame. f and rt are the pixel-average values for the given template and for the corresponding image region. The dimensions of the template are given by its width m and height n. The location where the normalized correlation c(i, j) takes the maximum value is the location of the target. Subpixel accuracy was achieved by fitting a double parabolic function:

where ai (i = 0,1, ⋯ 5) are coefficients to be determined by least squares method. Template matching algorithms may fail if ascertaining the blurry images or upon the motion of the object itself being complex, and this includes tilting, rotation, and geometric deformation \[40\]. To address this issue, when the correlation coefficient c is lower than a certain thresh old, the template matching algorithm will be replaced by the CNN-based tracking method.

3.1.3  Time‑domain correction

By solving the translation and rotation matrices derived from at least two known background points, the original coordinates of an object before camera motion can be accurately inferred from its coordinates after the motion. The transformation of the coordinates of a point P due to camera motion can be described by the affine transform model:

where \[ Xi , Yi \]T represents the original image coordinates of the point P, \[ Xi ′, Yi ′ \]T are the coordinates after camera motion, 휃 is the rotation angle of the camera around its opti cal axis, and \[ΔX, ΔY\] represents the translation components in the image plane. Solving these parameters provides the means to reconstruct the pre-motion coordinates and ensures reliable displacement measurements. (3) c(i, j)= ∑m x=1 ∑n y=1 (f(x, y)− f)(rt(x + i, y + i)− rt)

� ∑m x=1 ∑n y=1 f(x, y)− f) �1 2 � ∑m x=1 ∑n y=1 (rt(x + i, y + i)− rt) �1 2 ,

c(x, y)= a (4) 0 + a1x + a2y + a3x2 + a4xy + a5y2 ,

(5) \[ X� i Y� i \] = \[ cos 휃 sin 휃 −sin 휃 cos 휃 \]\[ Xi Yi \] + \[ ΔX ΔY \] , 3.1.4  Frequency‑domain correction

Purely time-domain correction may not offer a full solution to eliminate noise from camera movements, which mix object and camera motion signals. VMD method separate the object's vibration signal from the noise induced by the camera to get denoised vibration signals for further investigation.

3.2  Identification of modal frequencies and damping ratios

The identification of modal frequencies and damping ratios is the basis for evaluating the dynamic performance of flex ible PV support structures under wind loading. Recently, the VMD-SH method developed by Cai et al. \[19, 20\] integrates VMD \[15\], SDESA \[17\], and HCEO \[18\]. The application of this method in structural systems such as high-rise build ings has shown its robustness and accuracy in extracting the modal frequencies and damping ratios from signals with close frequency intervals and low damping ratios. In this paper, the VMD-SH method will be used to identify the modal frequen cies and damping ratios. VMD is employed as the primary signal decomposition technique due to its ability to separate a mixed signal into mutually independent components (MICs). Unlike traditional methods that suffer from issues such as mode mixing and end effects, VMD iteratively minimizes the bandwidth of each modal component while determining its center frequency. The decomposition is framed as a constrained variational optimiza tion problem, expressed as:

where 휇k represents each mode, fk is the center frequency, 훿(t) is the Dirac distribution, x(t) is the input signal, K is the number of modes. The choice of K is guided by two main principles: first, the value of K should be greater than the number of prominent peaks observed in the power spectrum of the measured signal. Second, the decomposed modes should exhibit minimal energy leakage outside the target frequency bands. After decomposition, each single-mode component is processed by NExT \[11, 35\] to obtain free decay response. Then, using SDESA \[17\] to identify the natural frequency. The SDESA offering superior accuracy and robustness against noise compared to the HT. It calculates instantaneous fre quency based on the discrete energy operator: (6) min { ∑ N

k=1 ‖ ‖ ‖ ‖ 휕t\[(훿(t)+ j 휋t )∗ 휇k(t)\]e−j⋅2휋fk t ‖ ‖ ‖ ‖ 2

2 } ∑ N

k=1 휇k = x(t),


<!-- Page 10 -->

3330 Journal of Civil Structural Health Monitoring (2025) 15:3321–3343

123 where x(n) is the discrete signal, fs is the sampling frequency and f(n) devotes the actual frequency of x(n). This approach mitigates end effects, ensuring precise identification of natu ral frequencies. To identify damping ratios, the HCEO \[18\] is applied to the free decay signals of each mode. The method computes the energy dissipated per vibration cycle and derives the damping ratio 휉 as:

where Ei is the energy of each half-cycle. While the original VMD-SH was designed for frequency and damping ratio identification, this study proposes an extended approach to also identify mode shapes, as detailed in Sect. 3.3.

3.3  Identification and verification of mode shapes

To obtain the mode shape for a particular mode, the modal responses of a structure at all sensor locations are consid ered. The mode shape vector for a specific mode is obtained by using the values of the modal response data at a local minimum or maximum from all sensor signals. Therefore, the mode shape vector for the kth mode of the structure can be expressed as \[27\]:

where Sk,j is the modal response of the kth mode at the jth sensing location, tm is the time that the local minimum or (7) { 휓d(x(n)) = \[x(n)\]2 − x(n − 1)x(n + 1) y(n)= x(n)− x(n − 1) Ωc(n)= cos−1 � 1 − 휓d (y(n)) 2휓d (x(n)) �

f(n)=Ωc(n)fs∕2휋 ,

(8) { Ei = ∫ ti+Td∕2 ti x2(t)dt C = ln � E1+E3+⋅⋅⋅+E2N−1 E2+E4+⋅⋅⋅+E2N �

휉 = C √ 4휋2+C2 ,

Φk ={Sk,1(tm), Sk,2(tm), ⋅⋅⋅, Sk,j (tm), ⋅⋅⋅, Sk,N(tm)} (9) T, maximum of modal response has occurred as shown by the dashed line in Fig. 7, and N is the total number of sensors. The process of identifying kth mode shape using data col lected from three sensors is demonstrated in Fig. 7. The modal assurance criterion (MAC) \[43\] serves as a quantitative measure of consistency (degree of linearity) between estimates of a modal vector. The MAC facili tates the comparison of modal vectors derived from dif ferent sources, allowing for the assessment of consistency between FE results and field measurement results. The MAC is defined as follows \[43\]:

In this equation, {휓cr} is modal vector for reference c mode r, {휓dr} is modal vector for reference d mode r. MAC is between zero, representing no consistent correspondence, and one, representing a consistent correspondence.

### 4  Results and analysis

The first fourth-order modal frequencies and damping ratios of the flexible PV support structure are identified from the single velocity sensor; and the spatial mode shapes for these modes are identified from integration of recorded videos and velocity sensors measurement. Furthermore, the FE model is updated by optimizing the three main modeling parameters to minimize the difference between the field-measured and FE modal frequencies.

4.1  Preliminary analysis of field‑measured data

In test 1, 2 and 3, segments of the naturally decaying vibra tion signal following artificial excitation were selected for analysis. In test 4, a 50-min ambient excitation signal was used. The power spectrum in Fig. 8a, b shows that test 1 and 2 are effectively excited single mode. Test 1 was domi nated by the half-wave vertical bending mode with a natural MAC (10) cdr = | | | {휓cr}T{휓∗ dr} | | | 2

{휓cr}T{휓∗ cr }{휓dr}T{휓∗ dr} .

Fig. 7  Illustration of the mode shape identification from modal responses

<!-- Image omitted -->


<!-- Page 11 -->

Journal of Civil Structural Health Monitoring (2025) 15:3321–3343 3331

123 Fig. 8  Time history and spectrum of test 1 to test 4

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->


<!-- Page 12 -->

3332 Journal of Civil Structural Health Monitoring (2025) 15:3321–3343

123 frequency of 1.49 Hz, while test 2 is dominated by the first order torsional mode with a natural frequency of 1.79 Hz. The power spectrum in Fig. 8c shows that while the target mode, the full-wave vertical bending mode, was excited with a natural frequency of 2.98 Hz, the vibration energy pre dominantly concentrates in the half-wave vertical bending mode. This indicates that the artificial excitation method is insufficient to isolate and excite the full-wave vertical bend ing mode independently. The power spectrum in Fig. 8d shows that the first third-order natural frequencies under wind excitation (1.49 Hz, 1.77 Hz, 2.97 Hz) closely matched those from artificial excitation (1.49 Hz, 1.79 Hz, 2.98 Hz) with slight difference due to aerodynamic stiffness \[44\]. And, Fig. 8d shows that the second-order torsional modal frequency is 3.53 Hz. An ambient vibration test using vision-based measure ment was conducted. Displacement signals obtained by M-DAVIM were convert to velocity signals after derivation and filtering, as shown in Fig. 9. Comparison between the power spectrum obtained from the velocity sensors (Fig. 8d) and vision-based measurements (Fig. 9) indicates that the velocity sensor has more significant third- and fourth-order spectral peaks. This allows for better separation of the third- and fourth-order modal components from background resonance and noise. Thus, for high-order modal parameter identification, the velocity sensors were chosen.

4.2  Frequency and damping identification from single‑sensor data

The measured data from velocity sensor 1 in test 4 were analyzed. The time history of the signal and the concerned frequency spectrum are presented in Fig. 10. In the VMD algorithm, parameter K was set to 10 to allow for consid eration of more vibration modes and removing low and high frequency vibrations that are not due to the structural vibration. Additionally, the convergence parameter 휀 was set to a value of 10−8 . Performing the VMD on the denoised vibration signals after low-pass filter with a cutoff frequency of 5 Hz, MICs and corresponding spectrum are shown in Fig. 11. The spectrum values for the four main frequencies of MICs are 3262, 9367, 1469, and 5136, as depicted in Fig. 11, which are remarkably close to the values presented in Fig. 10 (3320, 9393, 1501, and 5140), indicating that there is almost no energy leakage. By applying the NExT \[35\] method to each MICs, the free decay signals are obtained. Subsequently, the SDESA and HT methods are used to extract the amplitude envelope and Fig. 8  (continued)

Fig. 9  Vision-based measurement vibration signal under ambient excitation

<!-- Image omitted -->

<!-- Image omitted -->


<!-- Page 13 -->

Journal of Civil Structural Health Monitoring (2025) 15:3321–3343 3333

123 Fig. 10  Time history and spectrum of test 4

Fig. 11  Time history and spec trum of derived components by the VMD for test 4

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->


<!-- Page 14 -->

3334 Journal of Civil Structural Health Monitoring (2025) 15:3321–3343

123 time-varying frequency, as illustrated in Fig. 12. The identified time-varying frequency by the HT fluctuates violently, while the fluctuation of the time-varying frequency by the SDESA is low. The identified frequencies ( f ) and damping ratios (휉) are listed in Table 3. Fig. 12  Modal parameter identification results of the first four modes

Table 3  Identified frequencies and damping ratios

Mode f(Hz) 휉 by SH 휉 by HT

1 1.488 0.0172 0.0155 2 1.775 0.0065 0.0071 3 2.980 0.0098 0.013 4 3.526 0.0035 0.0043

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->


<!-- Page 15 -->

Journal of Civil Structural Health Monitoring (2025) 15:3321–3343 3335

123 4.3  FE model update based on field‑measured modal parameters

In the process of updating the FE model, an optimization problem is established to reduce the discrepancies between the experimental and computed modal natural frequencies. This is achieved by modifying the structural characteristics of selected members. Some research has paid attention to the influence of the number of model spans, the size of the PV module, the initial tension of the cables, whether to con sider the columns or not, and whether to consider the lateral connector or not, on the modal parameters of the FE model \[2, 5, 7, 45\]. Minimize:

Subject to:

Equation (11) establishes the objective function, where NF represents the total number of modes taken into account dur ing the FE model updating, which is set to 4. The weighting coefficients wi are 0.172, 0.485, 0.078 and 0.265 specified according to the peak value of the power spectrum of each order. Contrary to conventional uniform weighting schemes, this approach aligns modal significance with actual vibration energy distribution, the primary modal frequencies are given greater prominence, while the influence of secondary modes is reduced. The modal frequency fi,C is obtained by the FE model, while fi,M is identified from the measured velocity response. The optimization variables in Eq. (12) include initial tension reduction factor of the support-cables (con tinuous variable), additional mass of the metal frame (con tinuous variable) and presence of support columns (binary variable). Equation (12) sets the permissible limits for the optimization variables. The particle swarm optimization (PSO) \[46\] was employed to solve the FE model updating challenge. PSO is well-suited for optimizing problems with E = (11) ∑ NF

i=1 wi | | | | | fi,C − fi,M fi,M | | | | | , ∑ wi = 1.

Xi ∈{X}. (12) two continuous variables and one binary variable because it does not require the objective function to be differentiable, continuous, or have other smoothness properties \[47\]. The PSO parameters are defined as follows: a population of 20, a maximum of 30 iterations, and learning factors set at 1.0. Accordingly, the optimal solution of modal frequencies and the optimized parameter values were obtained. The optimal parameters, denoted as S6, include 0.83 reduction of ini tial tension, consideration of support columns and 2 kg of metal frame. For comparison, five additional parameter sets, labeled as S1 to S5, were selected. The complete parameter sets are detailed in Table 4, the corresponding FE modal frequencies are summarized in Table 5, and the frequency errors associated with the field-measured modal frequencies are shown in Table 6. As shown in Table 6, the relative errors between the first, second, and fourth-order modal frequencies of the updated model and the field-measured results are significantly reduced, from 13.61%, 23.92%, 21.11% to 0.47%, 1.52%, 0.28%, respectively. However, the relative error of the third order modal frequency increases from 3.38 to 8.46%. This can be attributed to the optimization objective (11), which transforms the multi-objective optimization problem into a single-objective problem using a weighting method. Since a multi-objective problem cannot be optimized simultaneously in all aspects, the error minimization is achieved by prior itizing the most important terms. Consequently, the error in the less important terms is enlarged. The third-order modal frequency term is given the lowest importance during the parameter update, leading to an increase in its error, despite the overall reduction in errors.

Table 4  FE model parameter set

Parameter set Initial tension reduction Columns Additional mass (kg)

S1 1.0 No 0 S2 1.0 No 2 S3 1.0 Yes 2 S4 0.83 No 0 S5 0.83 Yes 0 S6 (optimal) 0.83 Yes 2 Table 5  Frequencies for different parameter set

Parameter set f 1 (Hz) f 2 (Hz) f 3 (Hz) f 4 (Hz)

S1 1.69 2.20 3.08 4.24 S2 1.63 1.92 2.92 3.65 S3 1.54 1.85 2.92 3.63 S4 1.64 2.17 2.86 4.10 S5 1.53 2.08 2.87 4.01 S6 (optimal) 1.48 1.80 2.72 3.52

Table 6  Relative error of the first four natural frequencies

Parameter set 훿f 1 (%) 훿f 2 (%) 훿f 3 (%) 훿f 4 (%)

S1 13.61 23.92 3.36 21.11 S2 9.58 8.15 2.01 4.26 S3 3.53 4.21 2.01 3.68 S4 10.25 22.23 4.03 17.11 S5 2.86 17.16 3.69 14.54 S6 (optimal) 0.50 1.39 8.72 0.54


<!-- Page 16 -->

3336 Journal of Civil Structural Health Monitoring (2025) 15:3321–3343

123 Comparison of the different parameter sets shows how the model parameters affect the natural frequencies. Com paring S1 with S2 as well as S5 with S6, it can be seen that additional mass simultaneously reduces the first four order frequencies, and the torsional modal frequencies reduction is even greater. Furthermore, the effectiveness of adding addi tional mass is not affected by the consideration of columns and initial tension reduction. Comparison of S2 with S3 as well as S4 with S5 shows that consideration of columns reduces the first- and second-order modal frequencies and has less effect on the third- and fourth-order frequencies. Comparison of S1 with S4 as well as S3 with S6 shows that consideration of initial tension discounting decreases all modal frequencies.

4.4  Mode shape identification from multi‑sensor data

4.4.1  Mode shape identification using only real measurement points

For the first-order torsional mode, test 2 is selected for analysis. A slowly varying vertical offset with time is evi dent in the time history plot of Fig. 8b, generating unin tended low-frequency components in the power spectra of Fig. 8b. The low-frequency drift observed in Fig. 8b is likely due to quasi-static displacements induced by environmental wind, rather than noise from the camera measurements. In VMD method, parameter K was set to 3, the convergence parameter 휀 was set as 10−7 . Perform ing the VMD, the decomposed first-order torsional modal response and corresponding spectra are shown in Fig. 13. The VMD method effectively removes the low-frequency component signals. Points 1-4 and points 5-8 vibrate with equal amplitude but in opposite direction, differing by half phase, which is in line with the expected. According to Eq. (9), the decomposed first-order tor sional modal responses at the same moment from eight points are extracted, and the first-order torsional spa tial mode shape is reconstructed as shown in Fig. 14. In Fig. 14, P1–P4 are the fixed points represent the top of the PV support columns; red points represent mode shape based on field-measured data, and black points represent mode shape based on the updated FE model. The modal vectors and corresponding 1-MAC value are shown in Table 7, indicating high agreement in mode shape between the field-measurement and the updated FE model.

4.4.2  Virtual measurement point supplementation method

In test 1, the distribution of three measurement points is centralized, limiting the representation of the entire struc ture primarily due to the restricted camera placement. In test 3 and 4, the limited amount of sensors result in the difficulty in reflecting the entire structure. To address these issues, virtual points are constructed by combining structural symmetry, FE analysis and field-measurement results, mapping the identified results from real points to virtual points to reflect the entire structure. The arrangement of virtual points for test 1, 3 and 4 are shown in Fig. 15. According to the structural design draw ings, the PV support is symmetric along both axis 1 and axis 2. From the symmetry of the structure, the displace ments of a specific mode shape distributed equidistantly along the axis of symmetry at a pair of points (i, j) are equal or opposite:

Fig. 13  Modal responses of each point for first-order torsional mode

<!-- Image omitted -->


<!-- Page 17 -->

Journal of Civil Structural Health Monitoring (2025) 15:3321–3343 3337

123 The field-measured first-order torsional mode shapes exhibit equal values and opposite signs at measurement points 1–4 and 5–8. It shows the anti-symmetric charac ter of the first-order torsional mode shape along axis2, which validating the symmetry of the actual structure. According to the FE model, the half-wave vertical bend ing mode shape is symmetric along axis1 and symmetric along axis2, the full-wave vertical bending mode shape is symmetric along axis2 and the second-order torsional 휙i = 휙j or 휙i =−휙j (13) . mode shape is anti-symmetric along axis2. Therefore, for test 1, the mode shape mapping relationship between the virtual measuring point and the actual measuring point is:

For test 3, the mode shape mapping relationship between virtual and actual measurement point is:

For test 4, the mode shape mapping relationship between virtual and actual measurement point is: (14) 휙7−i = 휙i ,i = 1, 2, 3 휙i+6 = 휙i ,i = 1, 2, ..., 6.

휙i+4 = 휙i (15) ,i = 1, 2, 3, 4. Fig. 14  First-order torsional spatial mode shape

Table 7  Comparison of mode shapes from field identification and FE model Mode Method Mode shape vector 1-MAC 1 2 3 4 5 6 7 8

1 Field-measured 0.73 0.88 1 / / / / / 3.33× ­10–6 FEM 0.72 0.88 1 / / / / / 2 Field-measured 0.88 1 0.99 0.74 0.88 1 0.99 0.74 8.38× ­10–5 FEM 0.86 1 1 0.73 0.86 0.1 0.99 0.73 3 Field-measured 0.69 / 0.75 1 / / / / 5.18× ­10–2 FEM 0.82 / 0.82 1 / / / / 4 Field-measured 0.83 0.15 0.79 1 / / / / 3.41× ­10–2 FEM 0.79 0.18 0.79 1 / / / /

<!-- Image omitted -->


<!-- Page 18 -->

3338 Journal of Civil Structural Health Monitoring (2025) 15:3321–3343

123 4.4.3  Mode shape identification integrating real and virtual measurement points

For the half-wave vertical bending mode, test 1 is selected for analysis. Figure 8(a) shows a displacement change near 7 s on the time history plot that is not as expected, which may be due to the visual recognition point being interfered by ambient light or occlusion, resulting in errors in the target tracking algorithm. In addition, after 15 s the free decay amplitude decreases beyond the visual recognition resolution, resulting in a degraded signal quality. In VMD method, parameter K was set to 2 and the convergence 휙i+4 =−휙i (16) ,i = 1, 2, 3, 4. parameter 휀 was set as 10−7. Performing the VMD, the decomposed half-wave vertical bending modal response and corresponding spectra are shown in Fig. 16. In Fig. 16, the measurement error near 7 s is effectively corrected, point 1 to 3 are in the same phase. According to Eq. (9), the decomposed half-wave vertical bending responses at the same moment of three points are taken out, and according to Eq. (14), 4–12 virtual points results are supplemented to reconstruct the full-wave vertical bending spatial mode shape as shown in Fig. 17a, and the planar mode shape is shown in Fig. 17b. The modal vec tors and corresponding 1-MAC value are shown in Table 7, indicating high agreement in mode shape between the field measurement and the updated FE model. Fig. 15  Supplementary measurement points arrangement

Fig. 16  Modal responses of each point for half-wave vertical bending mode

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->


<!-- Page 19 -->

Journal of Civil Structural Health Monitoring (2025) 15:3321–3343 3339

123 For the full-wave vertical bending mode, test 3 is selected for analysis. The power spectra in Fig. 8c show multiple peaks dominated by the first-order mode, while the target mode lack high spectral peaks. In the VMD method, param eter K was set to 4 and the convergence parameter 휀 was set to 10−7 . Performing the VMD, the decomposed full-wave vertical bending modal response and corresponding spectra are shown in Fig. 18, where the Fourier spectra reveal a 2.98-Hz single peak, effectively separating the target modal response from the others. The acceleration signal is used in Fig. 18 to amplify the energy of the higher-frequency modal components, amplifying the full-wave vertical bending modal components and reducing the energy proportion of the first- and second-order modal components, allowing the Fig. 17  Half-wave vertical bending mode shape

Fig. 18  Modal responses of each point for full-wave vertical bending mode

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->


<!-- Page 20 -->

3340 Journal of Civil Structural Health Monitoring (2025) 15:3321–3343

123 VMD method to better retain the full-wave vertical modal response component. Point 2 is not shown due to its proxim ity to the stationary point of the target mode and due to the weak energy of the target modal component. According to Eq. (9), the decomposed full-wave verti cal bending responses at the same moment of three points are taken out, and according to Eq. (15), 5–8 virtual points results are supplemented to reconstruct the full-wave verti cal bending mode shape as shown in Fig. 19a, and the pla nar mode shape is shown in Fig. 19b. The modal vectors and corresponding 1-MAC value are shown in Table 7. The 1 − MAC is 5.18 × 10−2 , indicating high agreement in mode shape between the field measurement and the updated FE model, though less accurate than the first- and second-order mode. This discrepancy may arise from the larger difference in the full-wave vertical bending modal frequency between the updated FE model and field-measured. For the second-order torsional mode, test 4 is selected for analysis. The power spectra show multiple peaks and is dominated by first- and second-order modes as shown in Fig. 8d. In the VMD method, parameter K was set to 10 to consider more modes, and the convergence parameter 휀 was set to 10−7 . Performing the VMD, the decomposed second order torsional modal response and corresponding spectra are shown in Fig. 20, where the Fourier spectra reveal a 3.53-Hz single peak, effectively separating the target modal response from the others. The acceleration signal is used in Fig. 20 to amplify the second-order torsional modal com ponents and reduce the energy proportion of the first- and second-order modal components, allowing the VMD method to better retain the second-order torsional modal response component. According to Eq. (9), the mode shape from point 1 to 4 was obtained, and virtual points 5 to 8 were supplemented according to Eq. (14) to reconstruct the second-order tor sional mode shape, as shown in Fig. 21. The modal vec tors and corresponding 1-MAC value are shown in Table 7. Overall, the field-measured mode shape is in high agreement with the FE mode shape, but less accurate than the result from test 1 and test 2, better than test 4’s identified result. Moreover, in test 3 and 4, sensors are arranged in the same way, with point 2 located near the stationary point in both the third- and fourth-order modes. However, in test 4, the fourth-order modes can still be effectively separated from others. There are several reasons for this. First, as shown in Fig. 8c, d, whether under artificial or ambient excitation, the fourth-order mode exhibits a sig nificantly higher vibration energy ratio compared to the third-order mode. Second, in test 4, a longer time history segment, 560 s, was selected for analysis, which improved Fig. 19  Full-wave vertical bending mode shape

<!-- Image omitted -->

<!-- Image omitted -->


<!-- Page 21 -->

Journal of Civil Structural Health Monitoring (2025) 15:3321–3343 3341

123 the accuracy of the VMD method. Third, although VMD method can effectively separate modal independent com ponents from complex environmental excitation signals, its accuracy still falls short compared to signals obtained from individually excited modes.

### 5  Conclusions

A comprehensive field modal testing for flexible PV sup port structures is introduced, and the high-order modal Fig. 20  Modal responses of each point for second-order torsional mode

Fig. 21  Second-order torsional spatial mode shape

<!-- Image omitted -->

<!-- Image omitted -->


<!-- Page 22 -->

3342 Journal of Civil Structural Health Monitoring (2025) 15:3321–3343

123 parameters are identified in the first time. The data acquisi tion integrates motion adaptive vision-based measurement and velocity sensor measurement. The modal identification method integrates the VMD, SEDSA, HCEO, and VMD based mode shape identification method. The approach is utilized to identified first four modal frequencies, damp ing ratios and spatial mode shapes of flexible PV support structure from vision-based and sensor-based data. Fur thermore, an updated FE model is developed, incorpo rating cable tension reduction, column modeling, and the metal frames of the PV panels, to achieve a realistic FE modeling approach. Such field modal testing and mode identification method for the flexible PV support structure is verified to be an effective method. The following conclusions can be drawn from the study:

1. Artificial excitation can excite the first two order modes and vision-based measurement can effectively achieve high-precision identification of the low-order vibration modes. In contrast, the third and fourth modes are more challenging to excite individually. For those modes, ambient excitation combined with velocity sensors are more suitable. 2. The first four natural frequencies and damping ratios are identified. The first four modal frequencies are 1.49 Hz, 1.79 Hz, 2.98 Hz, and 3.53 Hz, and the first four damp ing ratios are 1.7%, 0.7%, 1.3%, and 0.4%. These damp ing ratios are lower than the 2% damping ratio specified in steel structure codes, indicating that attention should be given to the low damping characteristics, particularly when considering wind-induced vibrations. 3. The FE model updating method incorporating PSO accounts for cable tension reduction, columns mod eling, and the metal frame of the PV panels. Validation against field-measured modal frequencies demonstrates significant error reduction: relative discrepancies in the first four modes decreased from 13.61%, 23.92%, 3.36%, 21.11% to 0.5%, 1.39%, 8.72%, 0.54%. 4. The first four spatial mode shapes are identified from multi-measurement point signals based on the devel oped VMD method. These modes are characterized as follows: the half-wave vertical bending mode, the first-order torsional mode, the full-wave vertical bend ing mode and the second-order torsional mode. And the 1-MAC values of less than 0.06 reflect a high consist ency of the first four mode shapes between the field measurement and FE model.

Acknowledgements The work described in this paper was partially supported by Ningbo Key R&D Program (Project Nos. 2023Z221 and 2024Z287), the National Natural Science Foundation of China (Project No. 52478564) and Research Grants Council of Hong Kong Theme based Research Scheme (Grant No. T22-501/23-R). Data availability Data will be made available on request.

### Declarations

Conflict of interest The authors declare that they have no known com peting financial interests or personal relationships that could have ap peared to influence the work reported in this paper.

### References

1. Tamura Y, Kim YC, Yoshida A, Itoh T (2015) Wind-induced vibration experiment on solar wing. MATEC Web of Conf 24:04006. https://doi.org/10.1051/matecconf/20152404006 2. Kim YC, Shan W, Yang QS et al (2020) Effect of panel shapes on wind-induced vibrations of solar wing system under various wind environments. J Struct Eng 146:04020104. https://doi.org/ 10.1061/(ASCE)ST.1943-541X.0002642 3. Kim Y, Tamura Y, Yoshida A et al (2018) Experimental investiga tion of aerodynamic vibrations of solar wing system. Adv Struct Eng 21:2217–2226. https://doi.org/10.1177/1369433218770799 4. Liu J, Li S, Luo J, Chen Z (2023) Experimental study on critical wind velocity of a 33-meter-span flexible photovoltaic support structure and its mitigation. J Wind Eng Ind Aerodyn 236:105355. https://doi.org/10.1016/j.jweia.2023.105355 5. Liu J, Li S, Chen Z (2024) Experimental study on effect factors of wind-induced response of flexible photovoltaic support structure. Ocean Eng 307:118199. https://doi.org/10.1016/j.oceaneng.2024. 118199 6. He X, Ding H, Jing H et al (2020) Wind-induced vibration and its suppression of photovoltaic modules supported by suspension cables. J Wind Eng Ind Aerodyn 206:104275. https://doi.org/10. 1016/j.jweia.2020.104275 7. Kang X (2023) Experimental investigation on torsional aero dynamic instability characteristics of single-axis PV trackers. Shijiazhuang Tiedao University (In Chinese). https://doi.org/10. 27334/d.cnki.gstdy.2023.000499 8. Xu H, Ding K, Shen G et al (2024) Experimental investigation on wind-induced vibration of photovoltaic modules supported by suspension cables. Eng Struct 299:117125. https://doi.org/10. 1016/j.engstruct.2023.117125 9. Bao T, Li Z, Pu O et al (2023) Modal analysis of tracking photo voltaic support system. Sol Energy 265:112088. https://doi.org/ 10.1016/j.solener.2023.112088 10. Lei ZH (2023) Research on wind-induced vibration characteristics and control of large-span cable-supported photovoltaic support brackets structure by experimental test. Central South University (In Chinese). https://doi.org/10.27661/d.cnki.gzhnu.2023.003065 11. Han J, Zheng P, Wang H (2014) Structural modal parameter iden tification and damage diagnosis based on Hilbert–Huang trans form. Earthq Eng Eng Vib 13:101–111. https://doi.org/10.1007/ s11803-014-0215-3 12. Xin Y, Hao H, Li J (2019) Operational modal identification of structures based on improved empirical wavelet transform. Struct Control Health Monit 26:e2323. https://doi.org/10.1002/stc.2323 13. Huang NE, Shen Z, Long SR et al (1998) The empirical mode decomposition and the Hilbert spectrum for nonlinear and non stationary time series analysis. Proc R Soc Lond A 454:903–995. https://doi.org/10.1098/rspa.1998.0193 14. Huang NE (2014) Hilbert–Huang transform and its applications. World Scientific, vol 16 15. Dragomiretskiy K, Zosso D (2014) Variational mode decomposi tion. IEEE Trans Signal Process 62:531–544. https://doi.org/10. 1109/TSP.2013.2288675


<!-- Page 23 -->

Journal of Civil Structural Health Monitoring (2025) 15:3321–3343 3343

123 16. Wang T, Liu G (2009) An improved method to solve the end effect of EMD and its application on vibration signal. 2009 International Conference on Mechatronics and Automation. IEEE, Changchun, China, pp 3977–3981 17. Maragos P, Kaiser JF, Quatieri TF (1993) Energy separation in signal modulations with application to speech analysis. IEEE Trans Signal Process 41:3024–3051. https://doi.org/10.1109/78. 277799 18. Huang F, Wang X, Chen Z et al (2007) A new approach to iden tification of structural damping ratios. J Sound Vib 303:144–153. https://doi.org/10.1016/j.jsv.2006.12.026 19. Cai K, Huang M, Li X et al (2023) Modal parameter identification of tall buildings based on variational mode decomposition and energy separation. Wind Struct 37:445–460. https://doi.org/10. 12989/WAS.2023.37.6.445 20. Cai K, Huang M, Wang C et al (2024) A combined approach to estimate modal parameters for updating the finite element model of a high-rise building. Struct Control Health Monit 2024:3650202. https://doi.org/10.1155/stc/3650202 21. Li H, Liao W, Liu B (2025) Identification of operational modal parameters for a large floodgate under hydraulic excitation using the blind source separation improved by Hankel matrix singular value and adaptive variational mode decomposition. J Civil Struct Health Monit. https://doi.org/10.1007/s13349-024-00906-6 22. He Y, Li Z, Yang JP (2024) Compressive sensing-based construc tion of high-resolution mode shapes for updating bridge boundary constraints. J Civil Struct Health Monit 14:1403–1422. https://doi. org/10.1007/s13349-024-00791-z 23. Chen JG, Wadhwa N, Cha YJ et al (2015) Modal identification of simple structures with high-speed video using motion magnifica tion. J Sound Vib 345:58–71. https://doi.org/10.1016/j.jsv.2015. 01.024 24. Sarrafi A, Poozesh P, Niezrecki C, Mao Z (2017) Mode extraction on wind turbine blades via phase-based video motion estimation. In: Meyendorf NG (ed). Portland, Oregon, USA, pp 101710E 25. Ji YF, Chang CC (2008) Nontarget stereo vision technique for spatiotemporal response measurement of line-like structures. J Eng Mech 134:466–474. https://doi.org/10.1061/(ASCE)0733- 9399(2008)134:6(466) 26. Feng D, Feng MQ (2016) Vision-based multipoint displacement measurement for structural health monitoring: vision-based dis placement measurement for SHM. Struct Control Health Monit 23:876–890. https://doi.org/10.1002/stc.1819 27. Bagheri A, Ozbulut OE, Harris DK (2018) Structural system iden tification based on variational mode decomposition. J Sound Vib 417:182–197. https://doi.org/10.1016/j.jsv.2017.12.014 28. Wang Z, Zhao F, Ji C (2021) Wind-induced vibration analysis of multi-row and multi-span flexible photovoltaic support. Eng J Wuhan Univ 54:75–79 (In Chinese) 29. Xie D, Fan J (2021) Wind vibration analysis of prestressed flexible photovoltaic support system. Build Struct 51:15–18. https://doi. org/10.19701/j.jzjg.2021.21.004. (In Chinese) 30. Chen Q, Niu H, Li H, Jiang D (2023) Aerodynamic stability and interference effect on a flexible photovoltaic based on wind tunnel test with aeroelastic model. J Build Struct 44:153–161. https://doi. org/10.14006/j.jzjgxb.2022.0891. (In Chinese) 31. Song Y, Yuan H, Du X (2025) Research on static and dynamic response of single layer flexible photovoltaic support structure. Building Structure 1–8 (In Chinese). http://kns.cnki.net/kcms/ detail/11.2833.TU.20230913.1607.003.html 32. Li JW, He YJ, Quan Y (2024) Study on wind vibration coefficient of single-layer cable-suspended photovoltaic support. J Arch Civ Eng 41:63–70. https://doi.org/10.19815/j.jace.2022.06088. (In Chinese) 33. Goyal D, Pabla BS (2016) The vibration monitoring methods and signal processing techniques for structural health monitoring: a review. Arch Computat Methods Eng 23:585–594. https://doi.org/ 10.1007/s11831-015-9145-0 34. Huang M, Li X, Cai K, Kareem A (2025) Motion adaptive vision based vibration measurement and modal identification for the roof masts of a tall building. Eng Struct 323:119278. https://doi.org/ 10.1016/j.engstruct.2024.119278 35. James G, Carne T, Laufer P (1993) The natural excitation tech nique (NExT) for modal parameter extraction from operating structures. Nasa Sti/recon Tech Rep 93:260–277 36. Cukaci CE, Soyoz S (2024) Vision-based identification of cable tensions and finite element model verification of a cable-stayed bridge. J Civil Struct Health Monit. https://doi.org/10.1007/ s13349-024-00884-9 37. Lu Z, Jiang T, Slavič J, Frøseth GT (2025) A multilevel bridge corrosion detection method by transformer-based segmentation in a stitched view. J Civil Struct Health Monit. https://doi.org/10. 1007/s13349-025-00928-8 38. Luo L, Feng MQ, Wu J (2020) A comprehensive alleviation technique for optical-turbulence-induced errors in vision based displacement measurement. Struct Control Health Monit 27(3):e2496. https://doi.org/10.1002/stc.2496 39. Zhu Q, Wu Q, Yue Y et al (2024) Vision transformer-based anomaly detection method for offshore platform monitoring data. Struct Control Health Monit 2024:1887212. https://doi.org/10. 1155/2024/1887212 40. Huang M, Zhang B, Lou W, Kareem A (2021) A deep learning augmented vision-based method for measuring dynamic displace ments of structures in harsh environments. J Wind Eng Ind Aero dyn 217:104758. https://doi.org/10.1016/j.jweia.2021.104758 41. Feng D, Feng M, Ozer E, Fukuda Y (2015) A vision-based sen sor for noncontact structural displacement measurement. Sensors 15:16557–16575. https://doi.org/10.3390/s150716557 42. Feng D, Feng MQ (2018) Computer vision for SHM of civil infrastructure: from dynamic response measurement to damage detection—a review. Eng Struct 156:105–117. https://doi.org/10. 1016/j.engstruct.2017.11.018 43. Allemang RJ (2003) The modal assurance criterion–twenty years of use and abuse. Sound Vib 37(8):14–23 44. Ge Y, Wen Z, Fang G et al (2024) Explicit solution framework and new insights of 3-DOF linear flutter considering various fre quency relationships. Eng Struct 307:117883. https://doi.org/10. 1016/j.engstruct.2024.117883 45. Li W, Ke S, Cai Z et al (2023) Instability mechanism and fail ure criteria of large-span flexible PV support arrays under severe wind. Sol Energy 264:112000. https://doi.org/10.1016/j.solener. 2023.112000 46. Kennedy J, Eberhart R (1995) Particle swarm optimization. In: Proceedings of ICNN'95-international conference on neural net works, vol 4, pp 1942–1948. https://doi.org/10.1109/ICNN.1995. 488968 47. Poli R, Kennedy J, Blackwell T (2007) Particle swarm optimiza tion: an overview. Swarm Intell 1:33–57. https://doi.org/10.1007/ s11721-007-0002-0

Publisher's Note Springer Nature remains neutral with regard to jurisdictional claims in published maps and institutional affiliations.

Springer Nature or its licensor (e.g. a society or other partner) holds exclusive rights to this article under a publishing agreement with the author(s) or other rightsholder(s); author self-archiving of the accepted manuscript version of this article is solely governed by the terms of such publishing agreement and applicable law.

